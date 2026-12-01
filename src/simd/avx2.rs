//! AVX2 kernels.
//!
//! Characters are mapped arithmetically from the RFC 4648 layout, so custom
//! alphabets are routed to scalar by the dispatcher.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use core::hint::black_box;
use cpu_dispatch::x86::stream256_with;
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m256i, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_extracti128_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_mullo_epi16, _mm256_or_si256, _mm256_permutevar8x32_epi32,
    _mm256_set_epi8, _mm256_set1_epi8, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_sub_epi8,
    _mm256_subs_epu8, _mm256_testz_si256,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_extracti128_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_mullo_epi16, _mm256_or_si256, _mm256_permutevar8x32_epi32,
    _mm256_set_epi8, _mm256_set1_epi8, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_sub_epi8,
    _mm256_subs_epu8, _mm256_testz_si256,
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

// Unroll factors, measured on Coffee Lake. Encode enters its out-of-line wide
// tier only with two iterations to amortize the call (one costs ~9% at 256 B).
// Decode plateaus from 3 vectors; 8 spills the LUTs.
const ENC_UNROLL: usize = 8;
const ENC_WIDE_MIN_ROUNDS: usize = 2 * ENC_UNROLL;
const DEC_UNROLL: usize = 4;

// Strides.

/// Input bytes an encode round consumes: the middle of a 32-byte load,
/// starting [`ENC_LEAD`] bytes in.
const ENC_ROUND_IN: usize = 24;
const ENC_ROUND_OUT: usize = 32;
const ENC_VEC: usize = 32;
const ENC_LEAD: usize = 4;
/// The first round permutes its own lead in, so `src` advances by only 20.
const ENC_FIRST_ADVANCE: usize = ENC_ROUND_IN - ENC_LEAD;

const DEC_BLOCK_IN: usize = 32;
const DEC_BLOCK_OUT: usize = 24;
/// Characters every decode pass leaves after itself. `pack_and_store!` writes
/// 4 bytes past [`DEC_BLOCK_OUT`]; a tail of at least 5 characters decodes to
/// enough bytes to cover that overhang within `decoded_len_estimate`.
const DEC_LEAD: usize = 5;
/// Offset of `pack_and_store!`'s second 16-byte store.
const DEC_PACK_LANE_OFF: usize = 12;
/// Bytes `pack_and_store!` writes.
const DEC_STORE_SPAN: usize = DEC_PACK_LANE_OFF + 16;

/// Encode constants, built once per call.
///
/// Reshuffle and single-LUT mapping after Alfred Klomp's `aklomp/base64` (BSD);
/// the URL-safe `translate` row is our own derivation.
struct EncodeConstantsAvx2 {
    reshuffle: __m256i,
    align_mul: __m256i,
    field_mask: __m256i,
    field_mul: __m256i,
    translate: __m256i,
    c51: __m256i,
    c25: __m256i,
}

#[target_feature(enable = "avx2")]
fn encode_constants_avx2<const URL: bool>() -> EncodeConstantsAvx2 {
    let translate = if URL {
        _mm256_setr_epi8(
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 0, 0, 65, 71, -4, -4, -4, -4,
            -4, -4, -4, -4, -4, -4, -17, 32, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 0, 0, 65, 71, -4, -4, -4, -4,
            -4, -4, -4, -4, -4, -4, -19, -16, 0, 0,
        )
    };

    EncodeConstantsAvx2 {
        reshuffle: _mm256_set_epi8(
            10, 11, 9, 10, 7, 8, 6, 7, 4, 5, 3, 4, 1, 2, 0, 1, 14, 15, 13, 14, 11, 12, 10, 11, 8,
            9, 7, 8, 5, 6, 4, 5,
        ),
        // `black_box` stops LLVM turning these power-of-two multiplies into
        // shift/blend sequences on the saturated shuffle port (-23..43%).
        align_mul: black_box(_mm256_set1_epi32(0x0010_0001)),
        field_mask: _mm256_set1_epi32(0x003F_03F0),
        field_mul: black_box(_mm256_set1_epi32(0x0100_0010)),
        translate,
        c51: _mm256_set1_epi8(51),
        c25: _mm256_set1_epi8(25),
    }
}

/// Encodes the middle 24 bytes of a 32-byte load into 32 characters.
///
/// The two multiplies move each group's four 6-bit fields into their own bytes,
/// at disjoint bit positions, so one `or` merges them.
#[target_feature(enable = "avx2")]
fn encode_vec_avx2(input: __m256i, k: &EncodeConstantsAvx2) -> __m256i {
    let shuffled = _mm256_shuffle_epi8(input, k.reshuffle);
    let aligned = _mm256_srli_epi16(_mm256_mullo_epi16(shuffled, k.align_mul), 10);
    let fields = _mm256_mullo_epi16(_mm256_and_si256(shuffled, k.field_mask), k.field_mul);
    let indices = _mm256_or_si256(aligned, fields);

    let lut_idx = _mm256_sub_epi8(
        _mm256_subs_epu8(indices, k.c51),
        _mm256_cmpgt_epi8(indices, k.c25),
    );
    _mm256_add_epi8(indices, _mm256_shuffle_epi8(k.translate, lut_idx))
}

/// The wide tier: as many [`ENC_UNROLL`]-round blocks as fill `dst`, reading
/// `src` from its start. `src` must hold every block's last 32-byte load.
///
/// Out of line on purpose: inlined, register pressure sinks the loads into the
/// arithmetic and reloads constants inside the loop (-15% at 64 KiB).
#[target_feature(enable = "avx2")]
#[inline(never)]
fn encode_wide_avx2<const NT: bool>(src: &[u8], dst: &mut [u8], k: &EncodeConstantsAvx2) {
    let (blocks, _) = dst.as_chunks_mut::<{ ENC_ROUND_OUT * ENC_UNROLL }>();
    if NT {
        let count = blocks.len();
        let out = blocks.as_flattened_mut().as_chunks_mut::<ENC_ROUND_OUT>().0;
        stream256_with(out, |stream| {
            for n in 0..count {
                for raw in load_block(src, n) {
                    stream.push(encode_vec_avx2(raw, k));
                }
            }
        });
    } else {
        for (n, out) in blocks.iter_mut().enumerate() {
            let out = out.as_chunks_mut::<ENC_ROUND_OUT>().0;
            for (raw, out) in load_block(src, n).into_iter().zip(out) {
                store(out, encode_vec_avx2(raw, k));
            }
        }
    }
}

/// The 32-byte loads of the wide tier's block `n`, all issued before any is
/// encoded.
#[target_feature(enable = "avx2")]
#[inline]
fn load_block(src: &[u8], n: usize) -> [__m256i; ENC_UNROLL] {
    const BLOCK_IN: usize = ENC_ROUND_IN * (ENC_UNROLL - 1) + ENC_VEC;
    let block = window::<BLOCK_IN>(src, ENC_ROUND_IN * ENC_UNROLL * n);
    let mut chunk = [_mm256_setzero_si256(); ENC_UNROLL];
    for (i, slot) in chunk.iter_mut().enumerate() {
        *slot = load(window(block, ENC_ROUND_IN * i));
    }
    chunk
}

#[target_feature(enable = "avx2")]
fn encode_impl_avx2<const URL: bool>(config: &Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    // The next round's load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (0, 0);

    let k = encode_constants_avx2::<URL>();

    if len >= ENC_VEC {
        let rounds = (len - ENC_LEAD) / ENC_ROUND_IN;

        // Steady-state rounds encode the middle 24 bytes of their load; the
        // first has no 4 bytes to its left, so it permutes its load down one
        // dword instead.
        let first = load(window(input, 0));
        let first = _mm256_permutevar8x32_epi32(first, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        store(window_mut(dst, 0), encode_vec_avx2(first, &k));
        i += ENC_FIRST_ADVANCE;
        o += ENC_ROUND_OUT;

        let mut remaining = rounds - 1;

        if remaining >= ENC_WIDE_MIN_ROUNDS {
            let wide = remaining - (remaining % ENC_UNROLL);
            // Every store is at `dst + 32 * n`, so one check covers all.
            let stream = len >= nt_store_min() && dst.as_ptr().addr().is_multiple_of(16);
            let out = &mut dst[o..o + ENC_ROUND_OUT * wide];
            if stream {
                encode_wide_avx2::<true>(&input[i..], out, &k);
            } else {
                encode_wide_avx2::<false>(&input[i..], out, &k);
            }
            i += ENC_ROUND_IN * wide;
            o += ENC_ROUND_OUT * wide;
            remaining -= wide;
        }

        while remaining > 0 {
            let chars = encode_vec_avx2(load(window(input, i)), &k);
            store(window_mut(dst, o), chars);

            i += ENC_ROUND_IN;
            o += ENC_ROUND_OUT;
            remaining -= 1;
        }

        // Repay the first round's short advance.
        i += ENC_LEAD;
    }

    scalar::encode_slice(config, &input[i..], &mut dst[o..]);
}

kernel! { "avx2" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_avx2(config: &Config, input: &[u8], dst: &mut [u8]) {
        if config.alphabet.is_url_safe() {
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

/// Decode constants.
///
/// Nibble-lookup validation after Wojciech Muła (with `@aqrit`'s `/` vs `+`
/// trick); the URL-safe tables are our own derivation, checked against all 256
/// bytes by `avx2_decode_lut_matches_scalar`.
struct DecodeConstantsAvx2 {
    lut_lo: __m256i,
    lut_hi: __m256i,
    lut_roll: __m256i,
    eq_char: __m256i,
    eq_shift: __m256i,
    pack_l1: __m256i,
    pack_l2: __m256i,
    pack_shuffle: __m256i,
    mask_nibble: __m256i,
}

/// A low-nibble validation row, complemented and broadcast to both lanes.
///
/// A byte is invalid iff `lut_lo[lo] & lut_hi[hi] != 0`. Complemented, that is
/// `andnot(lo, hi)`, which lets the shuffle take the raw byte: a byte `>= 0x80`
/// shuffles to 0, `andnot(0, hi) == hi`, and it is rejected without a mask.
const fn lut_lo_complement(row: [u8; 16]) -> [i8; 32] {
    let mut out = [0i8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (!row[i % 16]).cast_signed();
        i += 1;
    }
    out
}

/// Guard bits by high nibble: 2=`+/` (0x01), 3=digits (0x02),
/// 4/6=`A-O`/`a-o` (0x04), 5/7=`P-Z`/`p-z` (0x08).
const DEC_LUT_LO_STD: [i8; 32] = lut_lo_complement([
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B, 0x1A,
]);

/// Guard bits by high nibble: 2=`-` (0x01), 3=digits (0x02),
/// 4/6=`A-O`/`a-o` (0x04), 5=`P-Z_` (0x08), 7=`p-z` (0x20).
const DEC_LUT_LO_URL: [i8; 32] = lut_lo_complement([
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x3B, 0x3B, 0x3A, 0x3B, 0x33,
]);

#[target_feature(enable = "avx2")]
fn decode_constants_avx2<const URL: bool>() -> DecodeConstantsAvx2 {
    // 0x10 rejects every byte whose high nibble has no valid characters.
    let (lut_lo, lut_hi, lut_roll, eq_char, eq_shift) = if URL {
        let lut_hi = _mm256_setr_epi8(
            0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x20, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x10, 0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x20, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x10, 0x10, 0x10,
        );
        // ASCII -> index delta by high nibble; `_` is moved to slot 13.
        let lut_roll = _mm256_setr_epi8(
            0, 0, 17, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, -32, 0, 0, 0, 0, 17, 4, -65, -65, -71,
            -71, 0, 0, 0, 0, 0, -32, 0, 0,
        );
        (DEC_LUT_LO_URL, lut_hi, lut_roll, b'_', 8i8)
    } else {
        let lut_hi = _mm256_setr_epi8(
            0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x10, 0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10,
            0x10, 0x10, 0x10, 0x10,
        );
        // ASCII -> index delta by high nibble; `/` is moved to slot 1.
        let lut_roll = _mm256_setr_epi8(
            0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 19, 4, -65, -65, -71,
            -71, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        (DEC_LUT_LO_STD, lut_hi, lut_roll, b'/', -1i8)
    };

    let eq_char = _mm256_set1_epi8(eq_char.cast_signed());
    let eq_shift = _mm256_set1_epi8(eq_shift);

    DecodeConstantsAvx2 {
        lut_lo: cast(lut_lo),
        lut_hi,
        lut_roll,
        eq_char,
        eq_shift,
        pack_l1: cast(PACK_L1),
        pack_l2: cast(PACK_L2),
        pack_shuffle: cast(PACK_SHUFFLE),
        mask_nibble: _mm256_set1_epi8(0x0F),
    }
}

/// `URL` is a const parameter so the standard alphabet, whose `eq_shift` is
/// `-1`, drops the `vpand` from every vector.
#[target_feature(enable = "avx2")]
fn decode_impl_avx2<const URL: bool>(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    let len = input.len();
    // The next load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (0, 0);

    let DecodeConstantsAvx2 {
        lut_lo,
        lut_hi,
        lut_roll,
        eq_char,
        eq_shift,
        pack_l1,
        pack_l2,
        pack_shuffle,
        mask_nibble,
    } = decode_constants_avx2::<URL>();

    macro_rules! decode_vec {
        ($input:expr) => {{
            let hi_nibbles = _mm256_and_si256(_mm256_srli_epi16($input, 4), mask_nibble);

            let lo = _mm256_shuffle_epi8(lut_lo, $input);
            let hi = _mm256_shuffle_epi8(lut_hi, hi_nibbles);
            let err = _mm256_andnot_si256(lo, hi);

            let eq = _mm256_cmpeq_epi8($input, eq_char);
            let shift = if URL {
                _mm256_and_si256(eq, eq_shift)
            } else {
                eq
            };
            let roll_idx = _mm256_add_epi8(hi_nibbles, shift);
            let roll = _mm256_shuffle_epi8(lut_roll, roll_idx);
            let indices = _mm256_add_epi8($input, roll);

            (indices, err)
        }};
    }

    // Two 16-byte stores, 12 bytes apart: 24 bytes of output, and 4 more
    // that the next store or the tail overwrites.
    macro_rules! pack_and_store {
        ($indices:expr, $at:expr) => {{
            let m = _mm256_maddubs_epi16($indices, pack_l1);
            let p = _mm256_madd_epi16(m, pack_l2);
            let out = _mm256_shuffle_epi8(p, pack_shuffle);

            let span = window_mut::<DEC_STORE_SPAN>(dst, $at);
            store(window_mut(span, 0), _mm256_castsi256_si128(out));
            store(
                window_mut(span, DEC_PACK_LANE_OFF),
                _mm256_extracti128_si256::<1>(out),
            );
        }};
    }

    let safe_len = len.saturating_sub(DEC_LEAD);
    let block_wide = DEC_BLOCK_IN * DEC_UNROLL;
    let aligned_len_wide = safe_len - (safe_len % block_wide);
    let aligned_len_32 = safe_len - (safe_len % DEC_BLOCK_IN);

    // Errors are accumulated and checked once after the loops; output written
    // before an `Err` is unspecified anyway.
    let mut err_acc = _mm256_setzero_si256();

    // Each vector goes all the way to its store before the next is loaded;
    // holding all of them live runs out of registers.
    while i < aligned_len_wide {
        for j in 0..DEC_UNROLL {
            let raw = load(window(input, i + DEC_BLOCK_IN * j));
            let (indices, err) = decode_vec!(raw);
            err_acc = _mm256_or_si256(err_acc, err);
            pack_and_store!(indices, o + DEC_BLOCK_OUT * j);
        }

        i += DEC_BLOCK_IN * DEC_UNROLL;
        o += DEC_BLOCK_OUT * DEC_UNROLL;
    }

    while i < aligned_len_32 {
        let raw = load(window(input, i));
        let (indices, err) = decode_vec!(raw);
        err_acc = _mm256_or_si256(err_acc, err);

        pack_and_store!(indices, o);

        i += DEC_BLOCK_IN;
        o += DEC_BLOCK_OUT;
    }

    if _mm256_testz_si256(err_acc, err_acc) != 1 {
        return Err(Error::InvalidCharacter);
    }

    Ok(o + scalar::decode_slice(config, &input[i..], &mut dst[o..])?)
}

kernel! { "avx2" =>
    /// Decodes `input` into `dst`, which must hold its
    /// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
    pub(crate) fn decode_slice_avx2(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        if config.alphabet.is_url_safe() {
            decode_impl_avx2::<true>(config, input, dst)
        } else {
            decode_impl_avx2::<false>(config, input, dst)
        }
    }
}
