//! NEON kernels, tuned on Neoverse V2 (Graviton4).
//!
//! The block loops overlap: each iteration finishes one block, advances the
//! next and loads the one after. That takes 12% fewer cycles on V2 than one
//! block at a time, likely as fewer instructions fill the issue queues waiting
//! for their inputs.
//!
//! Vectors are moved one by one and (de)interleaved in registers, as `ld3`,
//! `ld4` and `st4` cost more on V2. Only `st3` is worth its price.

use super::{vector_end, window, window_mut};
use crate::{Alphabet, Config, Error, scalar};
use cpu_dispatch::aarch64::store_interleaved;
use cpu_dispatch::{cast, kernel, load, store};

use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x16x2_t, uint8x16x3_t, uint8x16x4_t, uint16x8_t, vaddq_u8,
    vandq_u8, vbslq_u8, vdupq_n_u8, vdupq_n_u16, veorq_u8, vmaxvq_u8, vorrq_u8, vqtbl1q_u8,
    vqtbl2q_u8, vqtbl4q_u8, vqtbx1q_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
    vreinterpretq_u16_u8, vreinterpretq_u32_u8, vshlq_u16, vshrq_n_u8, vshrq_n_u16, vshrq_n_u32,
    vsliq_n_u8, vsliq_n_u16, vsliq_n_u32, vsubq_u8, vtstq_u8, vuzp1q_u8, vuzp2q_u8,
};

#[cfg(test)]
mod tests;

/// Input bytes, or decoded ones, in a vector's four groups.
const VEC_BYTES: usize = 12;
/// Fewest bytes the encoder takes, and characters without padding the decoder
/// does: a 16-byte load of the input and store of the output fit.
const MIN_BYTES: usize = 16;
pub(super) const MIN_CHARS: usize = 22;

/// Picks a vector's groups `b0 b1 b2` from a load that starts with them, as
/// 16-bit lanes `b0:b1` and `b1:b2`.
const ENC_FIRST: [u8; 16] = [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10];
/// The same, from a load that ends with them.
const ENC_LAST: [u8; 16] = [5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14];

/// Shuffles for the last four groups of an input.
struct EncodeEnd {
    /// As [`ENC_LAST`], with 0 for each missing byte.
    groups: [u8; 16],
    /// Puts `=` for the missing characters.
    pad: [u8; 16],
    /// Without padding: moves the characters there are to the end.
    no_pad: [u8; 16],
}

/// By how many bytes the last group lacks.
static ENCODE_END: [EncodeEnd; 3] = [
    EncodeEnd {
        groups: ENC_LAST,
        pad: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        no_pad: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    },
    EncodeEnd {
        groups: [6, 5, 7, 6, 9, 8, 10, 9, 12, 11, 13, 12, 15, 14, 0xFF, 15],
        pad: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0xFF],
        no_pad: [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    },
    EncodeEnd {
        groups: [
            7, 6, 8, 7, 10, 9, 11, 10, 13, 12, 14, 13, 0xFF, 15, 0xFF, 0xFF,
        ],
        pad: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0xFF, 0xFF],
        no_pad: [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    },
];

/// A vector's 6-bit fields: those of even bytes, then those of odd ones. The
/// other bits are junk.
type Fields = (uint8x16_t, uint8x16_t);

#[inline]
#[target_feature(enable = "neon")]
fn load_bytes(src: &[u8; 48]) -> [uint8x16_t; 4] {
    [
        load(window(src, 0)),
        load(window(src, 12)),
        load(window(src, 24)),
        load(window(src, 32)),
    ]
}

/// The fields of the 12 bytes `shuffle` picks from `input`: `x >> 10`,
/// `x >> 4`, `x >> 6` and `x` of the lanes it makes.
#[inline]
#[target_feature(enable = "neon")]
fn split(input: uint8x16_t, shuffle: &[u8; 16]) -> Fields {
    let x = vreinterpretq_u16_u8(vqtbl1q_u8(input, load(shuffle)));
    let even = vshlq_u16(x, load::<int16x8_t>(&[-10, -6, -10, -6, -10, -6, -10, -6]));
    let odd = vshlq_u16(x, load::<int16x8_t>(&[4, 8, 4, 8, 4, 8, 4, 8]));
    (vreinterpretq_u8_u16(even), vreinterpretq_u8_u16(odd))
}

#[inline]
#[target_feature(enable = "neon")]
fn split_block([v0, v1, v2, v3]: [uint8x16_t; 4]) -> [Fields; 4] {
    [
        split(v0, &ENC_FIRST),
        split(v1, &ENC_FIRST),
        split(v2, &ENC_FIRST),
        split(v3, &ENC_LAST),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn to_chars(chars: uint8x16x4_t, (even, odd): Fields) -> uint8x16_t {
    let fields = vbslq_u8(vreinterpretq_u8_u16(vdupq_n_u16(0xFF00)), odd, even);
    vqtbl4q_u8(chars, vandq_u8(fields, vdupq_n_u8(0x3F)))
}

#[inline]
#[target_feature(enable = "neon")]
fn store_chars(chars: uint8x16x4_t, out: &mut [u8; 64], [f0, f1, f2, f3]: [Fields; 4]) {
    store(window_mut(out, 0), to_chars(chars, f0));
    store(window_mut(out, 16), to_chars(chars, f1));
    store(window_mut(out, 32), to_chars(chars, f2));
    store(window_mut(out, 48), to_chars(chars, f3));
}

/// Encodes as many blocks as `src` and `dst` both hold.
#[inline]
#[target_feature(enable = "neon")]
fn encode_blocks(chars: uint8x16x4_t, src: &[[u8; 48]], dst: &mut [[u8; 64]]) {
    let (Some(([first, second], src)), Some((dst, [last_1, last_0]))) =
        (src.split_first_chunk(), dst.split_last_chunk_mut())
    else {
        for (src, out) in src.iter().zip(dst) {
            store_chars(chars, out, split_block(load_bytes(src)));
        }
        return;
    };
    let mut fields = split_block(load_bytes(first));
    let mut bytes = load_bytes(second);
    for (src, out) in src.iter().zip(dst) {
        store_chars(chars, out, fields);
        fields = split_block(bytes);
        bytes = load_bytes(src);
    }
    store_chars(chars, last_1, fields);
    store_chars(chars, last_0, split_block(bytes));
}

kernel! { "neon" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_neon(config: &Config, input: &[u8], dst: &mut [u8]) {
        let len = input.len();
        if len < MIN_BYTES {
            return scalar::encode_slice(config, input, dst);
        }
        let chars = load::<uint8x16x4_t>(config.alphabet.as_bytes());

        // The last four groups go first: without padding their store starts
        // with up to two wrong characters, which the ones below overwrite.
        let groups = len.div_ceil(3);
        let lacks = 3 * groups - len;
        let shuffles = &ENCODE_END[lacks];
        let last = split(load(window(input, len - 16)), &shuffles.groups);
        let last = to_chars(chars, last);
        let (last, end) = if config.padding {
            (vqtbx1q_u8(vdupq_n_u8(b'='), last, load(&shuffles.pad)), 4 * groups)
        } else {
            (vqtbl1q_u8(last, load(&shuffles.no_pad)), 4 * groups - lacks)
        };
        store(window_mut(dst, end - 16), last);

        let (blocks, rest) = input[..len - 1].as_chunks();
        let (blocks_out, rest_out) = dst.split_at_mut(64 * blocks.len());
        encode_blocks(chars, blocks, blocks_out.as_chunks_mut().0);

        // One vector per 12 bytes of `rest`. The first has nothing before it
        // to load if there are no blocks.
        let at = len - 1 - rest.len();
        let outs = &mut rest_out.as_chunks_mut::<16>().0[..rest.len() / VEC_BYTES];
        for (j, out) in outs.iter_mut().enumerate() {
            let i = at + VEC_BYTES * j;
            let fields = if i == 0 {
                split(load(window(input, 0)), &ENC_FIRST)
            } else {
                split(load(window(input, i - 4)), &ENC_LAST)
            };
            store(out, to_chars(chars, fields));
        }
    }
}

/// Decode tables of a built-in alphabet: a character `c` becomes
/// `c + roll[c + start[c >> 2]]`, in wrapping bytes and with 0 for anything
/// past a table: its index if it is in the alphabet, else a value above 63.
///
/// `start` sends each run of four characters to a run of `roll` that maps the
/// valid ones and keeps the rest out of range. The tests check all 256 bytes.
struct DecodeTables {
    start: [u8; 32],
    roll: [i8; 16],
}

static DECODE_STD: DecodeTables = DecodeTables {
    start: [
        0, 252, 248, 244, 240, 236, 232, 228, 224, 220, 217, 218, 218, 214, 212, 196, 196, 193,
        189, 185, 181, 177, 174, 0, 159, 156, 152, 148, 144, 140, 137, 0,
    ],
    roll: [
        -71, -71, -71, -71, 19, -65, -65, -65, -65, 16, 4, 4, 4, 4, -65, -65,
    ],
};

static DECODE_URL: DecodeTables = DecodeTables {
    start: [
        1, 253, 249, 245, 241, 237, 233, 229, 225, 221, 217, 216, 218, 214, 212, 197, 197, 194,
        190, 186, 182, 178, 175, 161, 160, 157, 153, 149, 145, 141, 138, 0,
    ],
    roll: [
        -32, -71, -71, -71, -71, 17, -65, -65, -65, -65, 4, 4, 4, 4, -65, -65,
    ],
};

/// The first character a custom alphabet's table translates; `tbl4` covers the
/// next 64, `tbx1` 16 more.
const CUSTOM_START: u8 = b'+';

/// A custom alphabet's decode table over `+`..=`z`: index `| 0xC0` for its
/// characters, 0 for the rest, as `tbl` returns past the table. `None` if a
/// character of `chars` lies outside.
#[allow(clippy::cast_possible_truncation)] // `i < 64`
pub(crate) const fn decode_table(chars: &[u8; 64]) -> Option<[u8; 80]> {
    let mut table = [0; 80];
    let mut i = 0;
    while i < 64 {
        let Some(at) = chars[i].checked_sub(CUSTOM_START) else {
            return None;
        };
        if at as usize >= table.len() {
            return None;
        }
        table[at as usize] = i as u8 | 0xC0;
        i += 1;
    }
    Some(table)
}

/// Decode constants in registers: [`DecodeTables`], or a [`decode_table`] if
/// `CUSTOM`.
#[derive(Clone, Copy)]
struct DecodeConstants<const CUSTOM: bool> {
    start: uint8x16x2_t,
    roll: uint8x16_t,
    lo: uint8x16x4_t,
    hi: uint8x16_t,
}

#[inline]
#[target_feature(enable = "neon")]
fn decode_constants<const CUSTOM: bool>(
    alphabet: &Alphabet,
    table: &[u8; 80],
) -> DecodeConstants<CUSTOM> {
    let tables = if alphabet.is_url_safe() {
        &DECODE_URL
    } else {
        &DECODE_STD
    };
    DecodeConstants {
        start: load(&tables.start),
        roll: cast(tables.roll),
        lo: load(window(table, 0)),
        hi: load(window(table, 64)),
    }
}

/// 16 characters -> their indices, above 63 where a character is invalid.
#[inline]
#[target_feature(enable = "neon")]
fn translate<const CUSTOM: bool>(k: DecodeConstants<CUSTOM>, chars: uint8x16_t) -> uint8x16_t {
    if CUSTOM {
        let at = vsubq_u8(chars, vdupq_n_u8(CUSTOM_START));
        let lo = vqtbl4q_u8(k.lo, at);
        let entry = vqtbx1q_u8(lo, k.hi, vsubq_u8(at, vdupq_n_u8(64)));
        return veorq_u8(entry, vdupq_n_u8(0xC0));
    }
    let slot = vaddq_u8(chars, vqtbl2q_u8(k.start, vshrq_n_u8::<2>(chars)));
    vaddq_u8(chars, vqtbl1q_u8(k.roll, slot))
}

/// Planes of each quad's 1st, 2nd, 3rd and 4th character.
#[inline]
#[target_feature(enable = "neon")]
fn load_planes(src: &[u8; 64]) -> [uint8x16_t; 4] {
    let v0 = load(window(src, 0));
    let v1 = load(window(src, 16));
    let v2 = load(window(src, 32));
    let v3 = load(window(src, 48));
    let (even_0, odd_0) = (vuzp1q_u8(v0, v1), vuzp2q_u8(v0, v1));
    let (even_1, odd_1) = (vuzp1q_u8(v2, v3), vuzp2q_u8(v2, v3));
    [
        vuzp1q_u8(even_0, even_1),
        vuzp1q_u8(odd_0, odd_1),
        vuzp2q_u8(even_0, even_1),
        vuzp2q_u8(odd_0, odd_1),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn translate_planes<const CUSTOM: bool>(
    k: DecodeConstants<CUSTOM>,
    [c0, c1, c2, c3]: [uint8x16_t; 4],
) -> [uint8x16_t; 4] {
    [
        translate(k, c0),
        translate(k, c1),
        translate(k, c2),
        translate(k, c3),
    ]
}

/// Packs planes of indices into `out`, OR-ing them into `seen`.
#[inline]
#[target_feature(enable = "neon")]
fn store_planes(
    out: &mut [u8; 48],
    [i0, i1, i2, i3]: [uint8x16_t; 4],
    seen: uint8x16_t,
) -> uint8x16_t {
    let bytes = uint8x16x3_t(
        vsliq_n_u8::<2>(vshrq_n_u8::<4>(i1), i0),
        vsliq_n_u8::<4>(vshrq_n_u8::<2>(i2), i1),
        vsliq_n_u8::<6>(i3, i2),
    );
    store_interleaved(out, bytes);
    vorrq_u8(seen, vorrq_u8(vorrq_u8(i0, i1), vorrq_u8(i2, i3)))
}

/// Decodes as many blocks as `src` and `dst` both hold, OR-ing their indices
/// into `seen`.
#[inline]
#[target_feature(enable = "neon")]
fn decode_blocks<const CUSTOM: bool>(
    k: DecodeConstants<CUSTOM>,
    src: &[[u8; 64]],
    dst: &mut [[u8; 48]],
    mut seen: uint8x16_t,
) -> uint8x16_t {
    let (Some(([first, second], src)), Some((dst, [last_1, last_0]))) =
        (src.split_first_chunk(), dst.split_last_chunk_mut())
    else {
        for (src, out) in src.iter().zip(dst) {
            seen = store_planes(out, translate_planes(k, load_planes(src)), seen);
        }
        return seen;
    };
    let mut indices = translate_planes(k, load_planes(first));
    let mut chars = load_planes(second);
    for (src, out) in src.iter().zip(dst) {
        seen = store_planes(out, indices, seen);
        indices = translate_planes(k, chars);
        chars = load_planes(src);
    }
    seen = store_planes(last_1, indices, seen);
    store_planes(last_0, translate_planes(k, chars), seen)
}

/// Merges each quad of indices into the low 24 bits of a 32-bit lane; the high
/// ones are junk.
#[inline]
#[target_feature(enable = "neon")]
fn pack_quads(indices: uint8x16_t) -> uint8x16_t {
    let pairs: uint16x8_t = vreinterpretq_u16_u8(indices);
    let pairs = vsliq_n_u16::<6>(vshrq_n_u16::<8>(pairs), pairs);
    let quads = vreinterpretq_u32_u8(vreinterpretq_u8_u16(pairs));
    vreinterpretq_u8_u32(vsliq_n_u32::<12>(vshrq_n_u32::<16>(quads), quads))
}

/// Gathers the bytes of [`pack_quads`].
const QUAD_BYTES: [u8; 16] = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 3, 7, 11, 15];

/// Tables for the last four groups of an input.
struct DecodeEnd {
    /// Moves the last 16 characters to the end of their groups.
    chars: [u8; 16],
    /// As [`QUAD_BYTES`], with the bytes there are at the end.
    bytes: [u8; 16],
    /// The bits of [`pack_quads`] past the output, which must be zero.
    dropped: [u8; 16],
}

/// By how many characters the last group lacks.
static DECODE_END: [DecodeEnd; 3] = [
    DecodeEnd {
        chars: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        bytes: [3, 3, 3, 3, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12],
        dropped: [0; 16],
    },
    DecodeEnd {
        chars: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF],
        bytes: [3, 3, 3, 3, 3, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13],
        dropped: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0, 0, 0],
    },
    DecodeEnd {
        chars: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xFF, 0xFF],
        bytes: [3, 3, 3, 3, 3, 3, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14],
        dropped: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0, 0],
    },
];

/// [`decode_impl`] for inputs with blocks. Out of line, so that shorter ones
/// don't pay for the registers the block loop saves.
#[inline(never)]
#[target_feature(enable = "neon")]
fn decode_long<const CUSTOM: bool>(
    alphabet: &Alphabet,
    table: &[u8; 80],
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    decode_impl::<CUSTOM, true>(alphabet, table, input, dst)
}

/// Decodes `input`, at least [`MIN_CHARS`] without padding, and at most 64
/// unless `LONG`.
#[inline]
#[target_feature(enable = "neon")]
fn decode_impl<const CUSTOM: bool, const LONG: bool>(
    alphabet: &Alphabet,
    table: &[u8; 80],
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    let k = decode_constants::<CUSTOM>(alphabet, table);
    let len = input.len();

    // The last four groups go first: their store starts with junk, which the
    // ones below overwrite. Missing characters decode as index 0.
    let lacks = len.wrapping_neg() % 4;
    let end = (len + lacks) / 4 * 3 - lacks;
    let tables = &DECODE_END[lacks];
    let last = vqtbx1q_u8(
        vdupq_n_u8(alphabet.as_bytes()[0]),
        load(window(input, len - 16)),
        load(&tables.chars),
    );
    let indices = translate(k, last);
    let quads = pack_quads(indices);
    store(
        window_mut(dst, end - 16),
        vqtbl1q_u8(quads, load(&tables.bytes)),
    );
    // Every index, OR-ed together and checked once at the end; output written
    // before an `Err` is unspecified anyway.
    let mut seen = vorrq_u8(indices, vtstq_u8(quads, load(&tables.dropped)));

    let (mut rest, mut rest_out) = (&input[..len - 1], dst);
    if LONG {
        let blocks;
        (blocks, rest) = rest.as_chunks();
        let (blocks_out, after) = rest_out.split_at_mut(48 * blocks.len());
        seen = decode_blocks(k, blocks, blocks_out.as_chunks_mut().0, seen);
        rest_out = after;
    }
    let outs = rest_out.as_chunks_mut::<VEC_BYTES>().0;
    for (src, out) in rest.as_chunks().0.iter().zip(outs) {
        let indices = translate(k, load(src));
        seen = vorrq_u8(seen, indices);
        let bytes: [u8; 16] = cast(vqtbl1q_u8(pack_quads(indices), load(&QUAD_BYTES)));
        *out = *window(&bytes, 0);
    }

    if vmaxvq_u8(seen) > 63 {
        return Err(Error::InvalidCharacter);
    }
    Ok(end)
}

kernel! { "neon" =>
    /// Decodes `input` into `dst`, which must hold its
    /// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate). Custom
    /// alphabets without a [`decode_table`] run the scalar kernel.
    pub(crate) fn decode_slice_neon(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        let alphabet = config.alphabet;
        let end = vector_end(config, input).filter(|&end| end >= MIN_CHARS);
        let (Some(end), Some(table)) = (end, alphabet.neon_decode_table()) else {
            return scalar::decode_slice(config, input, dst);
        };
        let input = &input[..end];
        match (alphabet.is_custom(), end > 64) {
            (false, false) => decode_impl::<false, false>(alphabet, table, input, dst),
            (false, true) => decode_long::<false>(alphabet, table, input, dst),
            (true, false) => decode_impl::<true, false>(alphabet, table, input, dst),
            (true, true) => decode_long::<true>(alphabet, table, input, dst),
        }
    }
}
