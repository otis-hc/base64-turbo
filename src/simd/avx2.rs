//! AVX2 kernels.
//!
//! The built-in alphabets are mapped arithmetically, from their RFC 4648 layout.
//! Custom ones take the same code with `CUSTOM` set, which replaces that step
//! with a [`lookup`].

use super::{vector_end, window, window_mut};
use crate::{Alphabet, Config, Error, scalar};
use core::hint::black_box;
use cpu_dispatch::x86::stream256_with;
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, __m256i, _mm_and_si128, _mm_blendv_epi8, _mm_or_si128, _mm_set1_epi8,
    _mm_shuffle_epi8, _mm256_add_epi8, _mm256_and_si256, _mm256_broadcastsi128_si256,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi8, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_epi8,
    _mm256_max_epu8, _mm256_mullo_epi16, _mm256_or_si256, _mm256_set1_epi8, _mm256_set1_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_sub_epi8,
    _mm256_subs_epu8, _mm256_testz_si256, _mm256_xor_si256,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, _mm_and_si128, _mm_blendv_epi8, _mm_or_si128, _mm_set1_epi8,
    _mm_shuffle_epi8, _mm256_add_epi8, _mm256_and_si256, _mm256_broadcastsi128_si256,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi8, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_epi8,
    _mm256_max_epu8, _mm256_mullo_epi16, _mm256_or_si256, _mm256_set1_epi8, _mm256_set1_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_sub_epi8,
    _mm256_subs_epu8, _mm256_testz_si256, _mm256_xor_si256,
};

#[cfg(test)]
mod tests;

/// Floor for the non-temporal encode tier (crossover measured at 2-4 MiB on a
/// 9 MiB-L3 Coffee Lake).
const NT_STORE_MIN_LEN: usize = 4 << 20;

/// With a cache-resident destination, streaming lost up to ~39% below ~0.6x
/// LLC on the same machine.
const NT_LLC_EIGHTHS: usize = 5;

#[inline]
fn nt_store_min() -> usize {
    super::nontemporal_min(NT_STORE_MIN_LEN, NT_LLC_EIGHTHS)
}

/// Rounds the wide encode tier loads ahead of the ones it stores.
const ENC_AHEAD: usize = 3;
/// Blocks of [`ENC_AHEAD`] rounds the wide encode tier runs per iteration.
const ENC_STEP: usize = 4;
/// As [`ENC_AHEAD`], when streaming.
const ENC_STREAM_BLOCK: usize = 8;
/// Rounds from which the wide encode tier wins on Coffee Lake.
const ENC_WIDE_MIN_ROUNDS: usize = 10;

// Strides.

/// Input bytes an encode round consumes.
const ENC_ROUND_IN: usize = 24;
const ENC_ROUND_OUT: usize = 32;
/// Bytes a wide load reads on either side of its round.
const ENC_WIDE_EDGE: usize = 4;

const DEC_VEC_IN: usize = 32;
const DEC_VEC_OUT: usize = 24;
/// Each lane of a vector decodes to its own 12 bytes.
const DEC_LANE_OUT: usize = 12;
/// Bytes a block's last 16-byte store writes past the block's output.
const DEC_OVERHANG: usize = 16 - DEC_LANE_OUT;
/// Vectors the wide decode tier loads ahead of the ones it stores: 2 is 3-5%
/// faster around 1 KiB and as much slower from 16 KiB on Coffee Lake.
const DEC_AHEAD: usize = 4;
/// Blocks of [`DEC_AHEAD`] vectors it runs per iteration.
const DEC_STEP: usize = 2;
/// Characters from which it wins on Coffee Lake.
const DEC_WIDE_MIN: usize = 134;
/// Characters it leaves after itself: enough to decode to the
/// [`DEC_OVERHANG`].
const DEC_LEAD: usize = 6;

/// The window at `n <= 2` ends with `n` bytes of ones: a mask of the characters
/// the last group lacks.
const LACKS_MASK: [u8; 18] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF];

/// `table[i - FIRST]` for each byte `i` of `idx`, which must be in
/// `FIRST..FIRST + 16 * N` and below 128. `rows` are the table's rows of 16,
/// each XOR-ed with the one before it; `FIRST` is a multiple of 16.
///
/// `pshufb` uses an index's low 4 bits, or returns 0 if it is negative. Each
/// row's index is `i` minus the row's start, so the rows up to `i`'s own
/// remain, and all but that one cancel out.
#[target_feature(enable = "avx2")]
#[inline]
fn lookup<const FIRST: u8, const N: usize>(rows: &[__m256i; N], idx: __m256i) -> __m256i {
    let mut found = _mm256_shuffle_epi8(rows[0], idx);
    let mut start = FIRST;
    for &row in &rows[1..] {
        start += 16;
        let at = _mm256_sub_epi8(idx, _mm256_set1_epi8(start.cast_signed()));
        found = _mm256_xor_si256(found, _mm256_shuffle_epi8(row, at));
    }
    found
}

/// The rows of a [`lookup`], in both lanes.
#[target_feature(enable = "avx2")]
#[inline]
fn load_rows<const N: usize>(rows: &[[u8; 16]; N]) -> [__m256i; N] {
    let mut loaded = [_mm256_setzero_si256(); N];
    for (loaded, row) in loaded.iter_mut().zip(rows) {
        *loaded = _mm256_broadcastsi128_si256(load(row));
    }
    loaded
}

/// By how many characters the last group lacks: moves the last 16 characters
/// to the end of their groups.
const DEC_LAST_SHUFFLE: [[u8; 16]; 3] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x80],
    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x80, 0x80],
];

/// Encode constants.
///
/// Reshuffle and single-LUT mapping after Alfred Klomp's `aklomp/base64` (BSD);
/// the URL-safe `translate` row is our own derivation.
#[repr(C, align(32))]
struct EncodeTables {
    align_mul: [u32; 8],
    field_mul: [u32; 8],
    translate: [[i8; 16]; 2],
}

const fn encode_tables(c62: i8, c63: i8) -> EncodeTables {
    EncodeTables {
        align_mul: [0x0010_0001; 8],
        field_mul: [0x0100_0010; 8],
        translate: [[
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, c62, c63, 0, 0,
        ]; 2],
    }
}

static ENCODE_STD: EncodeTables = encode_tables(-19, -16);
static ENCODE_URL: EncodeTables = encode_tables(-17, 32);

/// [`EncodeTables`] in registers, built once per call.
struct EncodeConstantsAvx2<const CUSTOM: bool> {
    align_mul: __m256i,
    field_mask: __m256i,
    field_mul: __m256i,
    translate: __m256i,
    c51: __m256i,
    c25: __m256i,
    /// The alphabet, for [`lookup`]; replaces the three above if `CUSTOM`.
    rows: [__m256i; 4],
}

#[target_feature(enable = "avx2")]
#[inline]
fn encode_constants_avx2<const CUSTOM: bool>(alphabet: &Alphabet) -> EncodeConstantsAvx2<CUSTOM> {
    let tables = if alphabet.is_url_safe() {
        &ENCODE_URL
    } else {
        &ENCODE_STD
    };
    // `black_box` stops LLVM turning the power-of-two multiplies into
    // shift/blend sequences on the saturated shuffle port (-23..43%).
    let tables = black_box(tables);
    EncodeConstantsAvx2 {
        align_mul: cast(tables.align_mul),
        field_mask: _mm256_set1_epi32(0x003F_03F0),
        field_mul: cast(tables.field_mul),
        translate: cast(tables.translate),
        c51: _mm256_set1_epi8(51),
        c25: _mm256_set1_epi8(25),
        rows: load_rows(alphabet.encode_rows()),
    }
}

/// Picks the 12 bytes of each lane of a [`load_round`] for [`encode_vec_avx2`].
const ENC_RESHUFFLE: [[u8; 16]; 2] = [
    [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10],
    [5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14],
];

/// By how many bytes the last group lacks: the same for the last 16 bytes of
/// an input, with 0 for each missing byte.
const ENC_LAST_RESHUFFLE: [[u8; 16]; 3] = [
    [5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14],
    [6, 5, 7, 6, 9, 8, 10, 9, 12, 11, 13, 12, 15, 14, 0x80, 15],
    [
        7, 6, 8, 7, 10, 9, 11, 10, 13, 12, 14, 13, 0x80, 15, 0x80, 0x80,
    ],
];
/// By the same number, moves the last characters to the end of the vector.
const ENC_LAST_SHIFT: [[u8; 16]; 3] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
];

/// Encodes a [`load_round`] into 32 characters.
#[target_feature(enable = "avx2")]
#[inline]
fn encode_vec_avx2<const CUSTOM: bool>(round: __m256i, k: &EncodeConstantsAvx2<CUSTOM>) -> __m256i {
    encode_groups_avx2(_mm256_shuffle_epi8(round, cast(ENC_RESHUFFLE)), k)
}

/// Encodes groups `b0 b1 b2`, laid out as `b1 b0 b2 b1`.
///
/// The two multiplies move each group's four 6-bit fields into their own bytes,
/// at disjoint bit positions, so one `or` merges them.
#[target_feature(enable = "avx2")]
#[inline]
fn encode_groups_avx2<const CUSTOM: bool>(
    groups: __m256i,
    k: &EncodeConstantsAvx2<CUSTOM>,
) -> __m256i {
    let aligned = _mm256_srli_epi16(_mm256_mullo_epi16(groups, k.align_mul), 10);
    let fields = _mm256_mullo_epi16(_mm256_and_si256(groups, k.field_mask), k.field_mul);
    let indices = _mm256_or_si256(aligned, fields);
    if CUSTOM {
        return lookup::<0, 4>(&k.rows, indices);
    }

    let lut_idx = _mm256_sub_epi8(
        _mm256_subs_epu8(indices, k.c51),
        _mm256_cmpgt_epi8(indices, k.c25),
    );
    _mm256_add_epi8(indices, _mm256_shuffle_epi8(k.translate, lut_idx))
}

/// A round's 24 bytes: the first 12 at lane 0's start, the last 12 at lane
/// 1's end. Reads nothing past the round, so rounds need no lead or margin.
#[target_feature(enable = "avx2")]
#[inline]
fn load_round(round: &[u8; ENC_ROUND_IN]) -> __m256i {
    let lo: __m128i = load(window(round, 0));
    let hi: __m128i = load(window(round, 8));
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

/// Rounds `at..at + N` of `src`, each with one load that starts
/// [`ENC_WIDE_EDGE`] bytes before the round and ends as many after it.
#[target_feature(enable = "avx2")]
#[inline]
fn load_rounds<const N: usize>(src: &[u8], at: usize) -> [__m256i; N] {
    let mut raw = [_mm256_setzero_si256(); N];
    for (j, raw) in raw.iter_mut().enumerate() {
        *raw = load(window(src, ENC_ROUND_IN * (at + j)));
    }
    raw
}

#[target_feature(enable = "avx2")]
#[inline]
fn encode_wide_vec_avx2<const CUSTOM: bool>(
    round: __m256i,
    k: &EncodeConstantsAvx2<CUSTOM>,
) -> __m256i {
    let [at_0, at_4] = ENC_RESHUFFLE;
    encode_groups_avx2(_mm256_shuffle_epi8(round, cast([at_4, at_0])), k)
}

#[target_feature(enable = "avx2")]
#[inline]
fn store_rounds<const CUSTOM: bool>(
    out: &mut [[u8; ENC_ROUND_OUT]; ENC_AHEAD],
    raw: [__m256i; ENC_AHEAD],
    k: &EncodeConstantsAvx2<CUSTOM>,
) {
    for (raw, out) in raw.into_iter().zip(out) {
        store(out, encode_wide_vec_avx2(raw, k));
    }
}

/// The wide tier with non-temporal stores; `dst` must be 16-byte aligned.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn encode_stream_avx2<const CUSTOM: bool>(alphabet: &Alphabet, src: &[u8], dst: &mut [u8]) {
    let k = encode_constants_avx2::<CUSTOM>(alphabet);
    let rounds_out = dst.as_chunks_mut::<ENC_ROUND_OUT>().0;
    let rounds = rounds_out.len();
    stream256_with(rounds_out, |stream| {
        let mut at = 0;
        while at + ENC_STREAM_BLOCK <= rounds {
            for raw in load_rounds::<ENC_STREAM_BLOCK>(src, at) {
                stream.push(encode_wide_vec_avx2(raw, &k));
            }
            at += ENC_STREAM_BLOCK;
        }
        for at in at..rounds {
            let [raw] = load_rounds(src, at);
            stream.push(encode_wide_vec_avx2(raw, &k));
        }
    });
}

/// The wide tier: encodes as many rounds as `dst` holds, a multiple of
/// [`ENC_AHEAD`]. `src` is those rounds with [`ENC_WIDE_EDGE`] bytes on either
/// side.
///
/// Each round takes one load, where [`load_round`] takes two and an insert on
/// the ports the arithmetic needs.
#[target_feature(enable = "avx2")]
#[inline]
fn encode_wide_avx2<const CUSTOM: bool>(
    src: &[u8],
    dst: &mut [u8],
    k: &EncodeConstantsAvx2<CUSTOM>,
) {
    let rounds_out = dst.as_chunks_mut::<ENC_ROUND_OUT>().0;
    let Some((last, blocks)) = rounds_out.as_chunks_mut::<ENC_AHEAD>().0.split_last_mut() else {
        return;
    };
    // Each block's loads are issued before the previous block's stores, so
    // they never wait on store-address disambiguation.
    let mut raw = load_rounds(src, 0);
    let mut at = ENC_AHEAD;
    let (steps, rest) = blocks.as_chunks_mut::<ENC_STEP>();
    for outs in steps {
        // One bounds check per step.
        let ahead: &[u8; ENC_ROUND_IN * ENC_AHEAD * ENC_STEP + 2 * ENC_WIDE_EDGE] =
            window(src, ENC_ROUND_IN * at);
        for (j, out) in outs.iter_mut().enumerate() {
            let next = load_rounds(ahead, ENC_AHEAD * j);
            store_rounds(out, raw, k);
            raw = next;
        }
        at += ENC_AHEAD * ENC_STEP;
    }
    for out in rest {
        let ahead: &[u8; ENC_ROUND_IN * ENC_AHEAD + 2 * ENC_WIDE_EDGE] =
            window(src, ENC_ROUND_IN * at);
        let next = load_rounds(ahead, 0);
        store_rounds(out, raw, k);
        raw = next;
        at += ENC_AHEAD;
    }
    store_rounds(last, raw, k);
}

/// Encodes at least 16 bytes.
#[target_feature(enable = "avx2")]
fn encode_impl_avx2<const CUSTOM: bool>(config: &Config, input: &[u8], dst: &mut [u8]) {
    let k = encode_constants_avx2::<CUSTOM>(config.alphabet);
    // Rounds before the last 1..=24 bytes.
    let rounds = (input.len() - 1) / ENC_ROUND_IN;

    let mut done = 0;
    if rounds >= ENC_WIDE_MIN_ROUNDS {
        // The first round has nothing before it for a wide load to start in.
        store(
            window_mut(dst, 0),
            encode_vec_avx2(load_round(window(input, 0)), &k),
        );
        let wide = (input.len() - ENC_WIDE_EDGE) / ENC_ROUND_IN - 1;
        let wide = wide - wide % ENC_AHEAD;
        done = 1 + wide;

        let src = &input[ENC_ROUND_IN - ENC_WIDE_EDGE..ENC_ROUND_IN * done + ENC_WIDE_EDGE];
        let out = &mut dst[ENC_ROUND_OUT..ENC_ROUND_OUT * done];
        // Every store is at `dst + 32 * n`, so one check covers all.
        if input.len() >= NT_STORE_MIN_LEN
            && input.len() >= nt_store_min()
            && out.as_ptr().addr().is_multiple_of(16)
        {
            encode_stream_avx2::<CUSTOM>(config.alphabet, src, out);
        } else {
            encode_wide_avx2(src, out, &k);
        }
    }
    let (src, _) = input[ENC_ROUND_IN * done..ENC_ROUND_IN * rounds].as_chunks::<ENC_ROUND_IN>();
    let (out, _) = dst[ENC_ROUND_OUT * done..].as_chunks_mut::<ENC_ROUND_OUT>();
    for (round, out) in src.iter().zip(out) {
        store(out, encode_vec_avx2(load_round(round), &k));
    }

    // The last 12..=24 bytes, rounded up to whole groups: a lane for the first
    // 12 left and one for the last 12, which overlap in short inputs.
    let groups = input.len().div_ceil(3);
    let lacks = 3 * groups - input.len();
    let first_group = groups.saturating_sub(8);
    let first = _mm_shuffle_epi8(
        load(window(input, 3 * first_group)),
        load(&ENC_RESHUFFLE[0]),
    );
    let last = _mm_shuffle_epi8(
        load(window(input, input.len() - 16)),
        load(&ENC_LAST_RESHUFFLE[lacks]),
    );
    let chars = encode_groups_avx2(
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(first), last),
        &k,
    );
    let last = _mm256_extracti128_si256::<1>(chars);
    // Without padding, the first lane rewrites what precedes the shifted last.
    let (last, end) = if config.padding {
        let lacking = load(window(&LACKS_MASK, lacks));
        let pad = _mm_set1_epi8(b'='.cast_signed());
        (_mm_blendv_epi8(last, pad, lacking), 4 * groups)
    } else {
        let shift = load(&ENC_LAST_SHIFT[lacks]);
        (_mm_shuffle_epi8(last, shift), 4 * groups - lacks)
    };
    store(window_mut(dst, end - 16), last);
    store(
        window_mut(dst, 4 * first_group),
        _mm256_castsi256_si128(chars),
    );
}

kernel! { "avx2" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_avx2(config: &Config, input: &[u8], dst: &mut [u8]) {
        if input.len() < 16 {
            return scalar::encode_slice(config, input, dst);
        }
        if config.alphabet.is_custom() {
            encode_impl_avx2::<true>(config, input, dst);
        } else {
            encode_impl_avx2::<false>(config, input, dst);
        }
    }
}

// AVX2 decode packing: fold four 6-bit indices into a 24-bit group, then
// gather the three bytes of each group.
const PACK_L1: [i8; 32] = [
    0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01,
    0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01,
];

const PACK_L2: [i16; 16] = [
    0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001,
    0x1000, 0x0001, 0x1000, 0x0001,
];

const PACK_SHUFFLE: [i8; 32] = [
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12,
    -1, -1, -1, -1,
];

/// Decode tables: a character `c` becomes
/// `c + roll[max((c + lo[c & 15]) >> 3, floor) & 15]`, its index if it is in the
/// alphabet, else a value above 63.
///
/// `pshufb` semantics apply: a selector `>= 0x80` looks up 0. The shift runs on
/// 16-bit lanes without a mask, as `lo` clears the sum's low 3 bits for every
/// ASCII `c`. Other bytes leak into the lower byte of their lane only, and the
/// upper one, which nothing reaches, is then rejected itself. The tables come
/// from an exhaustive search; the tests check all pairs of bytes.
struct DecodeTables {
    lo: [u8; 16],
    roll: [i8; 16],
    floor: i8,
}

static DECODE_STD: DecodeTables = DecodeTables {
    lo: [
        40, 167, 166, 165, 164, 163, 162, 161, 160, 159, 150, 37, 220, 35, 34, 89,
    ],
    roll: [
        0, 16, -71, -71, 54, -65, 53, 48, 37, -71, 19, 4, -65, -65, -65, -65,
    ],
    floor: 2,
};

static DECODE_URL: DecodeTables = DecodeTables {
    lo: [
        32, 87, 86, 85, 84, 83, 82, 81, 80, 79, 206, 213, 212, 83, 210, 9,
    ],
    roll: [
        17, 4, -71, -65, -65, -65, 48, -71, -71, -71, 4, -65, 96, -32, -65, -71,
    ],
    floor: 4,
};

/// Decode constants; `lo`, `roll` and `floor` are [`DecodeTables`].
struct DecodeConstantsAvx2<const CUSTOM: bool> {
    lo: __m256i,
    roll: __m256i,
    floor: __m256i,
    /// Indices by character from the space on, `0xFF` if invalid, for
    /// [`lookup`]; replaces the three above if `CUSTOM`.
    rows: [__m256i; 6],
    pack_l1: __m256i,
    pack_l2: __m256i,
    pack_shuffle: __m256i,
}

#[target_feature(enable = "avx2")]
fn decode_constants_avx2<const CUSTOM: bool>(alphabet: &Alphabet) -> DecodeConstantsAvx2<CUSTOM> {
    let tables = if alphabet.is_url_safe() {
        &DECODE_URL
    } else {
        &DECODE_STD
    };
    DecodeConstantsAvx2 {
        lo: _mm256_broadcastsi128_si256(cast(tables.lo)),
        roll: _mm256_broadcastsi128_si256(cast(tables.roll)),
        floor: _mm256_set1_epi8(tables.floor),
        rows: load_rows(alphabet.decode_rows()),
        pack_l1: cast(PACK_L1),
        pack_l2: cast(PACK_L2),
        pack_shuffle: cast(PACK_SHUFFLE),
    }
}

/// 32 characters -> their indices, above 63 where a character is invalid.
#[target_feature(enable = "avx2")]
#[inline]
fn decode_vec_avx2<const CUSTOM: bool>(input: __m256i, k: &DecodeConstantsAvx2<CUSTOM>) -> __m256i {
    if CUSTOM {
        // Every byte outside ASCII becomes a space, which is always invalid.
        let ascii = _mm256_max_epi8(input, _mm256_set1_epi8(0x20));
        return lookup::<0x20, 6>(&k.rows, ascii);
    }
    let sum = _mm256_add_epi8(input, _mm256_shuffle_epi8(k.lo, input));
    let slot = _mm256_max_epu8(_mm256_srli_epi16(sum, 3), k.floor);
    _mm256_add_epi8(input, _mm256_shuffle_epi8(k.roll, slot))
}

/// 32 indices -> 24 bytes, 12 at the start of each lane.
#[target_feature(enable = "avx2")]
#[inline]
fn pack_vec_avx2<const CUSTOM: bool>(indices: __m256i, k: &DecodeConstantsAvx2<CUSTOM>) -> __m256i {
    let pairs = _mm256_maddubs_epi16(indices, k.pack_l1);
    _mm256_shuffle_epi8(_mm256_madd_epi16(pairs, k.pack_l2), k.pack_shuffle)
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_vecs<const N: usize>(src: &[[u8; DEC_VEC_IN]; N]) -> [__m256i; N] {
    let mut raw = [_mm256_setzero_si256(); N];
    for (raw, chars) in raw.iter_mut().zip(src) {
        *raw = load(chars);
    }
    raw
}

/// Decodes `raw` into `out`, which includes the last store's [`DEC_OVERHANG`],
/// and ORs the indices into `seen`.
#[target_feature(enable = "avx2")]
#[inline]
fn store_vecs<const CUSTOM: bool>(
    out: &mut [u8],
    raw: [__m256i; DEC_AHEAD],
    seen: &mut __m256i,
    k: &DecodeConstantsAvx2<CUSTOM>,
) {
    for (j, raw) in raw.into_iter().enumerate() {
        let indices = decode_vec_avx2(raw, k);
        *seen = _mm256_or_si256(*seen, indices);

        let bytes = pack_vec_avx2(indices, k);
        let at = DEC_VEC_OUT * j;
        store(window_mut(out, at), _mm256_castsi256_si128(bytes));
        store(
            window_mut(out, at + DEC_LANE_OUT),
            _mm256_extracti128_si256::<1>(bytes),
        );
    }
}

/// The wide tier: decodes `src` into `dst`, whose first bytes past the output,
/// [`DEC_OVERHANG`] of them, are overwritten. ORs the indices into `seen`.
#[target_feature(enable = "avx2")]
#[inline]
fn decode_wide_avx2<const CUSTOM: bool>(
    src: &[[[u8; DEC_VEC_IN]; DEC_AHEAD]],
    dst: &mut [u8],
    seen: &mut __m256i,
    k: &DecodeConstantsAvx2<CUSTOM>,
) {
    const BLOCK_OUT: usize = DEC_VEC_OUT * DEC_AHEAD;
    let Some((first, blocks)) = src.split_first() else {
        return;
    };
    // Loads run ahead of the stores, as in `encode_wide_avx2`.
    let mut raw = load_vecs(first);
    let mut o = 0;
    let (steps, rest) = blocks.as_chunks::<DEC_STEP>();
    for step in steps {
        // One bounds check per step.
        let out: &mut [u8; BLOCK_OUT * DEC_STEP + DEC_OVERHANG] = window_mut(dst, o);
        for (j, next) in step.iter().enumerate() {
            let next = load_vecs(next);
            store_vecs(&mut out[BLOCK_OUT * j..], raw, seen, k);
            raw = next;
        }
        o += BLOCK_OUT * DEC_STEP;
    }
    for next in rest {
        let next = load_vecs(next);
        store_vecs(
            window_mut::<{ BLOCK_OUT + DEC_OVERHANG }>(dst, o),
            raw,
            seen,
            k,
        );
        raw = next;
        o += BLOCK_OUT;
    }
    store_vecs(
        window_mut::<{ BLOCK_OUT + DEC_OVERHANG }>(dst, o),
        raw,
        seen,
        k,
    );
}

/// Stores the 12 bytes a lane decodes to, and nothing past them.
#[target_feature(enable = "avx2")]
#[inline]
fn store_lane(out: &mut [u8; DEC_LANE_OUT], lane: __m128i) {
    let [a, b, c, _]: [u32; 4] = cast(lane);
    let ab = u64::from(a) | u64::from(b) << 32;
    *window_mut(out, 0) = ab.to_le_bytes();
    *window_mut(out, 8) = c.to_le_bytes();
}

#[target_feature(enable = "avx2")]
fn decode_impl_avx2<const CUSTOM: bool>(
    alphabet: &Alphabet,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    let k = decode_constants_avx2::<CUSTOM>(alphabet);
    // The next load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (0, 0);

    // Every index, OR-ed together and checked once at the end; output written
    // before an `Err` is unspecified anyway.
    let mut seen = _mm256_setzero_si256();
    if input.len() >= DEC_WIDE_MIN {
        let blocks = input[..input.len() - DEC_LEAD]
            .as_chunks()
            .0
            .as_chunks::<DEC_AHEAD>()
            .0;
        decode_wide_avx2(blocks, dst, &mut seen, &k);
        i = DEC_VEC_IN * DEC_AHEAD * blocks.len();
        o = DEC_VEC_OUT * DEC_AHEAD * blocks.len();
    }
    while input.len() - i > DEC_VEC_IN {
        let indices = decode_vec_avx2(load(window(input, i)), &k);
        seen = _mm256_or_si256(seen, indices);
        let bytes = pack_vec_avx2(indices, &k);
        let out: &mut [u8; DEC_VEC_OUT] = window_mut(dst, o);
        store(window_mut(out, 0), _mm256_castsi256_si128(bytes));
        store_lane(
            window_mut(out, DEC_LANE_OUT),
            _mm256_extracti128_si256::<1>(bytes),
        );
        i += DEC_VEC_IN;
        o += DEC_VEC_OUT;
    }

    // The last 16..=32 characters: a lane for the first 16 whose groups are
    // left, and one for the last 16, which overlap in short inputs. Characters
    // the last group lacks decode as index 0.
    let lacks = input.len().wrapping_neg() % 4;
    let end = input.len() + lacks;
    let first: __m128i = load(window(input, end.saturating_sub(DEC_VEC_IN)));
    let last: __m128i = load(window(input, input.len() - 16));
    let zero = _mm_set1_epi8(alphabet.as_bytes()[0].cast_signed());
    let last = _mm_or_si128(
        _mm_shuffle_epi8(last, load(&DEC_LAST_SHUFFLE[lacks])),
        _mm_and_si128(zero, load(window(&LACKS_MASK, lacks))),
    );
    let indices = decode_vec_avx2(
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(first), last),
        &k,
    );
    seen = _mm256_or_si256(seen, indices);
    let bytes = pack_vec_avx2(indices, &k);
    let last: [u8; 16] = cast(_mm256_extracti128_si256::<1>(bytes));

    let at = end.saturating_sub(DEC_VEC_IN) / 4 * 3;
    store_lane(window_mut(dst, at), _mm256_castsi256_si128(bytes));

    // The last lane without the `lacks` bytes past the output, which hold
    // exactly the bits that must be zero. Its first 8 bytes rewrite the zeros
    // shifted into its last 8.
    let end = end / 4 * 3;
    let tail = u64::from_le_bytes(*window(&last, DEC_LANE_OUT - 8));
    let dropped = (tail >> 40) >> (24 - 8 * lacks);
    *window_mut(dst, end - lacks - 8) = (tail << (8 * lacks)).to_le_bytes();
    *window_mut::<8>(dst, end - DEC_LANE_OUT) = *window(&last, 0);

    if _mm256_testz_si256(seen, _mm256_set1_epi8(!63)) != 1 || dropped != 0 {
        return Err(Error::InvalidCharacter);
    }
    Ok(end - lacks)
}

kernel! { "avx2" =>
    /// Decodes `input` into `dst`, which must hold its
    /// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
    pub(crate) fn decode_slice_avx2(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        let end = vector_end(config, input).filter(|&end| end >= 16);
        let Some(end) = end else {
            return scalar::decode_slice(config, input, dst);
        };
        if config.alphabet.is_custom() {
            decode_impl_avx2::<true>(config.alphabet, &input[..end], dst)
        } else {
            decode_impl_avx2::<false>(config.alphabet, &input[..end], dst)
        }
    }
}
