//! WebAssembly SIMD128 kernels.
//!
//! An engine without SIMD rejects the whole module that holds one SIMD
//! instruction, so there is no runtime detection: these are compiled in where
//! the target or the `wasm-simd` feature enables `simd128`. Each function
//! enables it itself, so the feature needs no global flag; on wasm a
//! `target_feature` function is safe to call.
//!
//! The built-in alphabets are mapped arithmetically, as on AVX2, and custom
//! ones through [`lookup_rows`].
//!
//! Every [`lookup`] index is below 16 or above 127, where `relaxed-simd`'s
//! swizzle gives the same bytes on every engine, without the range fix-up they
//! add to `swizzle` on x86.

use super::{DECODE_STD, DECODE_URL, DecodeTables, window, window_mut};
use crate::{Config, Error, scalar};
use core::array::{from_mut, from_ref};
use core::hint::black_box;

use core::arch::wasm32::{
    i8x16, i8x16_add, i8x16_gt, i8x16_max, i8x16_sub, i8x16_swizzle, i16x8_mul, i16x8_shl,
    i32x4_dot_i16x8, u8x16, u8x16_avgr, u8x16_splat, u8x16_sub_sat, u16x8_shr, u32x4,
    u32x4_extract_lane, u64x2, u64x2_extract_lane, v128, v128_and, v128_any_true, v128_or,
};

#[cfg(test)]
mod tests;

/// Safe code has no `v128.load`; LLVM fuses the two lanes into one.
#[inline]
#[target_feature(enable = "simd128")]
fn load(src: &[u8; 16]) -> v128 {
    u64x2(
        u64::from_le_bytes(*window(src, 0)),
        u64::from_le_bytes(*window(src, 8)),
    )
}

/// As [`load`], for `v128.store`.
#[inline]
#[target_feature(enable = "simd128")]
fn store(dst: &mut [u8; 16], v: v128) {
    *window_mut(dst, 0) = u64x2_extract_lane::<0>(v).to_le_bytes();
    *window_mut(dst, 8) = u64x2_extract_lane::<1>(v).to_le_bytes();
}

/// `table[i]` for each byte `i` of `idx`, 0 where `i > 127`; no `i` may lie
/// in 16..=127.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    core::arch::wasm32::i8x16_relaxed_swizzle(table, idx)
}

/// `table[i]` for each byte `i` of `idx`, 0 where `i > 127`; no `i` may lie
/// in 16..=127.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    i8x16_swizzle(table, idx)
}

/// `table[i]` for each byte `i` of `idx`, which must be below `16 * N`, from
/// the table's rows of 16.
///
/// The swizzle returns 0 outside a row. The relaxed one would need its indices
/// masked for that, which costs as much as it saves.
#[inline]
#[target_feature(enable = "simd128")]
fn lookup_rows<const N: usize>(rows: &[v128; N], mut idx: v128, c16: v128) -> v128 {
    let mut found = u8x16_splat(0);
    for &row in rows {
        found = v128_or(found, i8x16_swizzle(row, idx));
        idx = i8x16_sub(idx, c16);
    }
    found
}

/// The rows of a [`lookup_rows`].
#[inline]
#[target_feature(enable = "simd128")]
fn load_rows<const N: usize>(table: &[u8]) -> [v128; N] {
    let mut rows = [u8x16_splat(0); N];
    for (n, row) in rows.iter_mut().enumerate() {
        *row = load(window(table, 16 * n));
    }
    rows
}

/// `u32x4_splat`, usable in constants.
const fn splat(lane: u32) -> v128 {
    u32x4(lane, lane, lane, lane)
}

/// Encode constants. [`black_box`] hides them from LLVM, which would turn the
/// shuffle into an `i8x16.shuffle` (V8 rebuilds its mask on every use), the
/// multiply into a per-lane shift, which wasm lacks, and the compare into an
/// unsigned one (five instructions on x86).
#[derive(Clone, Copy)]
struct EncodeConstants<const CUSTOM: bool> {
    /// Picks the first 12 bytes of a 16-byte load.
    first_12: v128,
    /// Picks the last 12.
    last_12: v128,
    scale: v128,
    field_mask: v128,
    c51: v128,
    c25: v128,
    /// Character minus index for each range: `A`-`Z`, `a`-`z`, ten times the
    /// digits, then indices 62 and 63.
    offsets: v128,
    /// The alphabet, for [`lookup_rows`]; replaces the three above if `CUSTOM`.
    rows: [v128; 4],
    c16: v128,
}

const fn encode_constants<const CUSTOM: bool>(
    offset62: i8,
    offset63: i8,
) -> EncodeConstants<CUSTOM> {
    EncodeConstants {
        first_12: u8x16(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10),
        last_12: u8x16(5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14),
        scale: splat(0x0010_0001),
        field_mask: splat(0x3F00_3F00),
        c51: splat(0x3333_3333),
        c25: splat(0x1919_1919),
        offsets: i8x16(
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, offset62, offset63, 0, 0,
        ),
        rows: [splat(0); 4],
        c16: splat(0x1010_1010),
    }
}

static ENC_STD: EncodeConstants<false> = encode_constants(-19, -16);
static ENC_URL: EncodeConstants<false> = encode_constants(-17, 32);
/// Without its `rows`.
static ENC_CUSTOM: EncodeConstants<true> = encode_constants(0, 0);

/// 12 bytes of a 16-byte load, picked by `shuffle`, -> 16 characters.
#[inline]
#[target_feature(enable = "simd128")]
fn encode_vec<const CUSTOM: bool>(input: v128, shuffle: v128, k: &EncodeConstants<CUSTOM>) -> v128 {
    // Lanes of 16 bits [b0:b1 | b1:b2] (big-endian within each). Scaling the
    // odd lanes by 16 puts both lanes' fields at bits 15..10 and 9..4.
    let x = i16x8_mul(lookup(input, shuffle), k.scale);
    let indices = v128_or(u16x8_shr(x, 10), v128_and(i16x8_shl(x, 4), k.field_mask));
    if CUSTOM {
        return lookup_rows(&k.rows, indices, k.c16);
    }
    // Range 0 for indices 0..=25, 1 for 26..=51, then one each.
    let range = i8x16_sub(u8x16_sub_sat(indices, k.c51), i8x16_gt(indices, k.c25));
    i8x16_add(indices, lookup(k.offsets, range))
}

/// Shortest input [`encode_slice_simd128`] takes: its last load covers the 16
/// bytes before the end of the whole groups.
const ENC_MIN: usize = 18;

/// Encodes `input` into `dst`, which must hold its encoded length.
#[target_feature(enable = "simd128")]
pub(crate) fn encode_slice_simd128(config: &Config, input: &[u8], dst: &mut [u8]) {
    if input.len() < ENC_MIN {
        return scalar::encode_slice(config, input, dst);
    }
    if config.alphabet.is_custom() {
        return encode_custom(config, input, dst);
    }
    let k = *black_box(if config.alphabet.is_url_safe() {
        &ENC_URL
    } else {
        &ENC_STD
    });
    encode_impl(config, input, dst, &k);
}

/// Out of line: inlined, its registers cost the built-in alphabets 1-2 ns a
/// call in V8.
#[inline(never)]
#[target_feature(enable = "simd128")]
fn encode_custom(config: &Config, input: &[u8], dst: &mut [u8]) {
    let k = EncodeConstants {
        rows: load_rows(config.alphabet.as_bytes()),
        ..*black_box(&ENC_CUSTOM)
    };
    encode_impl(config, input, dst, &k);
}

/// Inlined, so that the constants stay in registers.
#[inline]
#[target_feature(enable = "simd128")]
fn encode_impl<const CUSTOM: bool>(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
    k: &EncodeConstants<CUSTOM>,
) {
    // 12 bytes a step. After the first, loads start 4 bytes early, so none
    // reaches past its step.
    let first = encode_vec(load(window(input, 0)), k.first_12, k);
    store(window_mut(dst, 0), first);

    // Four steps a round. The fourth load comes from a second view, as the
    // round's loads span 52 bytes. Loads 12 apart share no 8-byte half, so
    // LLVM keeps each `load` one `v128.load`.
    let fourth = input[12..].as_chunks::<48>().0;
    let rounds = input[8..].as_chunks::<48>().0.iter().zip(fourth);
    for ((src, src4), out) in rounds.zip(dst[16..].as_chunks_mut::<64>().0) {
        let raw = [
            load(window(src, 0)),
            load(window(src, 12)),
            load(window(src, 24)),
            load(window(src4, 32)),
        ];
        for (raw, out) in raw.into_iter().zip(out.as_chunks_mut::<16>().0) {
            store(out, encode_vec(raw, k.last_12, k));
        }
    }

    let (mut i, mut o) = (12 + 48 * fourth.len(), 16 + 64 * fourth.len());
    while i + 12 <= input.len() {
        let v = encode_vec(load(window(input, i - 4)), k.last_12, k);
        store(window_mut(dst, o), v);
        i += 12;
        o += 16;
    }

    // Whole groups left get one more step, ending at the last of them and
    // rewriting part of the one before.
    let groups = (input.len() - i) / 3;
    if groups > 0 {
        (i, o) = (i + 3 * groups, o + 4 * groups);
        let v = encode_vec(load(window(input, i - 16)), k.last_12, k);
        store(window_mut(dst, o - 16), v);
    }
    scalar::encode_partial(config, &input[i..], &mut dst[o..]);
}

const DEC_BLOCK_IN: usize = 16;
const DEC_BLOCK_OUT: usize = 12;

/// Decode constants, hidden from LLVM like [`EncodeConstants`]; `lo` and `roll`
/// are [`DecodeTables`].
#[derive(Clone, Copy)]
struct DecodeConstants<const CUSTOM: bool> {
    lo: v128,
    roll: v128,
    nibble: v128,
    /// Keeps a [`lookup`] index's low nibble and bit 7: `pshufb`'s semantics,
    /// which the tables rely on, without the range engines disagree on.
    index_mask: v128,
    /// Indices by character from the space on, `0xFF` if invalid, for
    /// [`lookup_rows`]; replaces the four above if `CUSTOM`.
    rows: [v128; 6],
    c16: v128,
    space: v128,
    #[cfg(target_feature = "relaxed-simd")]
    pack_l1: v128,
    pack_l2: v128,
    /// Picks bytes 2, 1, 0 of each 32-bit lane: a quad's 24 bits, big-endian.
    pack_shuffle: v128,
}

const fn decode_constants<const CUSTOM: bool>(tables: &DecodeTables) -> DecodeConstants<CUSTOM> {
    let (lo, roll) = (&tables.lo, &tables.roll);
    DecodeConstants {
        lo: u8x16(
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], lo[8], lo[9], lo[10], lo[11],
            lo[12], lo[13], lo[14], lo[15],
        ),
        roll: i8x16(
            roll[0], roll[1], roll[2], roll[3], roll[4], roll[5], roll[6], roll[7], roll[8],
            roll[9], roll[10], roll[11], roll[12], roll[13], roll[14], roll[15],
        ),
        nibble: splat(0x0F0F_0F0F),
        index_mask: splat(0x8F8F_8F8F),
        rows: [splat(0); 6],
        c16: splat(0x1010_1010),
        space: splat(0x2020_2020),
        #[cfg(target_feature = "relaxed-simd")]
        pack_l1: splat(0x0140_0140),
        pack_l2: splat(0x0001_1000),
        pack_shuffle: u8x16(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 3, 7, 11, 15),
    }
}

static DEC_STD: DecodeConstants<false> = decode_constants(&DECODE_STD);
static DEC_URL: DecodeConstants<false> = decode_constants(&DECODE_URL);
/// Without its `rows`.
static DEC_CUSTOM: DecodeConstants<true> = decode_constants(&DECODE_STD);

/// 6-bit values `a`, `b` in each 16-bit lane -> `a << 6 | b`.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs<const CUSTOM: bool>(indices: v128, k: &DecodeConstants<CUSTOM>) -> v128 {
    // The multipliers fit `i7`, where every engine gives the same result.
    core::arch::wasm32::i16x8_relaxed_dot_i8x16_i7x16(indices, k.pack_l1)
}

/// 6-bit values `a`, `b` in each 16-bit lane -> `a << 6 | b`.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs<const CUSTOM: bool>(indices: v128, _: &DecodeConstants<CUSTOM>) -> v128 {
    v128_or(u16x8_shr(indices, 8), u16x8_shr(i16x8_shl(indices, 8), 2))
}

/// 16 characters -> their indices, above 63 where a character is invalid.
#[inline]
#[target_feature(enable = "simd128")]
fn decode_vec<const CUSTOM: bool>(input: v128, k: &DecodeConstants<CUSTOM>) -> v128 {
    if CUSTOM {
        // Every byte outside ASCII becomes a space, which is always invalid.
        let ascii = i8x16_max(input, k.space);
        return lookup_rows(&k.rows, i8x16_sub(ascii, k.space), k.c16);
    }
    let hi = v128_and(u16x8_shr(input, 4), k.nibble);
    let sum = i8x16_add(lookup(k.lo, v128_and(input, k.index_mask)), hi);
    let slot = v128_and(u8x16_avgr(input, sum), k.index_mask);
    i8x16_add(input, lookup(k.roll, slot))
}

/// 16 indices -> 12 bytes, then 4 of no meaning.
#[inline]
#[target_feature(enable = "simd128")]
fn pack_vec<const CUSTOM: bool>(indices: v128, k: &DecodeConstants<CUSTOM>) -> v128 {
    lookup(
        i32x4_dot_i16x8(merge_pairs(indices, k), k.pack_l2),
        k.pack_shuffle,
    )
}

/// Decodes `N` vectors, OR-ing their indices into `seen`. All but the last
/// store 4 bytes too many, which the next one rewrites.
#[inline]
#[target_feature(enable = "simd128")]
fn decode_block<const N: usize, const CUSTOM: bool>(
    src: &[[u8; DEC_BLOCK_IN]; N],
    out: &mut [[u8; DEC_BLOCK_OUT]; N],
    seen: &mut v128,
    k: &DecodeConstants<CUSTOM>,
) {
    let out = out.as_flattened_mut();
    for (n, src) in src.iter().enumerate() {
        let indices = decode_vec(load(src), k);
        *seen = v128_or(*seen, indices);

        let bytes = pack_vec(indices, k);
        let at = DEC_BLOCK_OUT * n;
        if n + 1 < N {
            store(window_mut(out, at), bytes);
        } else {
            *window_mut(out, at) = u64x2_extract_lane::<0>(bytes).to_le_bytes();
            *window_mut(out, at + 8) = u32x4_extract_lane::<2>(bytes).to_le_bytes();
        }
    }
}

/// Decodes `input` into `dst`, which must hold its
/// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
#[target_feature(enable = "simd128")]
pub(crate) fn decode_slice_simd128(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    if config.alphabet.is_custom() {
        return decode_custom(config, input, dst);
    }
    let k = black_box(if config.alphabet.is_url_safe() {
        &DEC_URL
    } else {
        &DEC_STD
    });
    decode_impl(config, input, dst, k)
}

/// Out of line, as [`encode_custom`].
#[inline(never)]
#[target_feature(enable = "simd128")]
fn decode_custom(config: &Config, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let k = DecodeConstants {
        rows: load_rows(&config.alphabet.decode_table()[0x20..0x80]),
        ..*black_box(&DEC_CUSTOM)
    };
    decode_impl(config, input, dst, &k)
}

/// Inlined, as [`encode_impl`].
#[inline]
#[target_feature(enable = "simd128")]
fn decode_impl<const CUSTOM: bool>(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
    k: &DecodeConstants<CUSTOM>,
) -> Result<usize, Error> {
    // The final quad is left to scalar if it is padded or partial.
    let body = (input.len() - usize::from(input.last() == Some(&b'='))) / 4 * 4;
    if body < DEC_BLOCK_IN {
        return scalar::decode_slice(config, input, dst);
    }
    // Every index, OR-ed together and checked once at the end.
    let mut seen = u8x16_splat(0);
    let (src, _) = input[..body].as_chunks::<DEC_BLOCK_IN>();
    let (out, _) = dst[..body / 4 * 3].as_chunks_mut::<DEC_BLOCK_OUT>();
    let (src4, src1) = src.as_chunks::<4>();
    let (out4, out1) = out[..src.len()].as_chunks_mut::<4>();
    for (src, out) in src4.iter().zip(out4) {
        decode_block(src, out, &mut seen, k);
    }
    for (src, out) in src1.iter().zip(out1) {
        decode_block(from_ref(src), from_mut(out), &mut seen, k);
    }
    // One more vector, ending at `body` and rewriting part of the one before.
    if !body.is_multiple_of(DEC_BLOCK_IN) {
        let at = body - DEC_BLOCK_IN;
        let out = window_mut(dst, at / 4 * 3);
        decode_block(from_ref(window(input, at)), from_mut(out), &mut seen, k);
    }

    if v128_any_true(v128_and(seen, u8x16_splat(!63))) {
        return Err(Error::InvalidCharacter);
    }

    let o = body / 4 * 3;
    if body == input.len() {
        return Ok(o);
    }
    Ok(o + scalar::decode_slice(config, &input[body..], &mut dst[o..])?)
}
