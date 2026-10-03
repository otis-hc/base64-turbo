//! AVX2 kernels.
//!
//! Characters are mapped arithmetically from the RFC 4648 layout, so custom
//! alphabets are routed to scalar by the dispatcher.

use super::{PACK_L1, PACK_L2, PACK_SHUFFLE};
use crate::{Config, Error};
use core::hint::black_box;

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, __m256i, _mm_storeu_si128, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set_epi8, _mm256_set1_epi8,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi8, _mm256_subs_epu8,
    _mm256_testz_si256,
};
#[cfg(all(target_arch = "x86", not(miri)))]
use core::arch::x86::{_mm_sfence, _mm_stream_si128};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, _mm_storeu_si128, _mm256_add_epi8, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set_epi8, _mm256_set1_epi8,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_sub_epi8, _mm256_subs_epu8,
    _mm256_testz_si256,
};
#[cfg(all(target_arch = "x86_64", not(miri)))]
use core::arch::x86_64::{_mm_sfence, _mm_stream_si128};

#[cfg(any(kani, test))]
mod verify;

/// Floor for the non-temporal encode tier (crossover measured at 2-4 MiB on a
/// 9 MiB-L3 Coffee Lake).
#[cfg(not(miri))]
const NT_STORE_MIN_LEN: usize = 4 << 20;
#[cfg(miri)]
const NT_STORE_MIN_LEN: usize = 1024;

#[inline]
fn nt_store_min() -> usize {
    super::nontemporal_min(NT_STORE_MIN_LEN)
}

// Unroll factors, measured on Coffee Lake. Encode enters its out-of-line wide
// tier only with two iterations to amortize the call (one costs ~9% at 256 B).
// Decode plateaus from 3 vectors; 8 spills the LUTs.
const ENC_UNROLL: usize = 8;
const ENC_WIDE_MIN_ROUNDS: usize = 2 * ENC_UNROLL;
const DEC_UNROLL: usize = 4;

// Strides. The Kani index proofs in `verify` import these rather than
// restating them.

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

/// # Safety
/// `dst` must be valid for a 32-byte write, and 16-byte aligned when `NT`.
#[target_feature(enable = "avx2")]
unsafe fn store_chars_avx2<const NT: bool>(dst: *mut u8, chars: __m256i) {
    if NT {
        #[cfg(miri)]
        unsafe {
            _mm256_storeu_si256(dst.cast::<__m256i>(), chars);
        }
        #[cfg(not(miri))]
        {
            let half = dst.cast::<__m128i>();
            unsafe {
                _mm_stream_si128(half, _mm256_castsi256_si128(chars));
                _mm_stream_si128(half.add(1), _mm256_extracti128_si256(chars, 1));
            }
        }
    } else {
        unsafe { _mm256_storeu_si256(dst.cast::<__m256i>(), chars) };
    }
}

/// The wide tier: `rounds` (a multiple of [`ENC_UNROLL`]) steady-state rounds.
///
/// Out of line on purpose: inlined, register pressure sinks the loads into the
/// arithmetic and reloads constants inside the loop (-15% at 64 KiB).
///
/// # Safety
/// For every `i < rounds`, `src.add(24 * i)` must be valid for a 32-byte read
/// and `dst.add(32 * i)` for a 32-byte write; when `NT`, `dst` must also be
/// 16-byte aligned.
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn encode_wide_avx2<const NT: bool, const URL: bool>(
    src: *const u8,
    dst: *mut u8,
    rounds: usize,
    k: &EncodeConstantsAvx2,
) {
    let mut src = src;
    let mut dst = dst;
    let mut remaining = rounds;

    while remaining >= ENC_UNROLL {
        let mut chunk = [_mm256_setzero_si256(); ENC_UNROLL];
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = unsafe { _mm256_loadu_si256(src.add(ENC_ROUND_IN * i).cast::<__m256i>()) };
        }
        for (i, raw) in chunk.into_iter().enumerate() {
            let chars = encode_vec_avx2(raw, k);
            unsafe { store_chars_avx2::<NT>(dst.add(ENC_ROUND_OUT * i), chars) };
        }

        src = unsafe { src.add(ENC_ROUND_IN * ENC_UNROLL) };
        dst = unsafe { dst.add(ENC_ROUND_OUT * ENC_UNROLL) };
        remaining -= ENC_UNROLL;
    }

    #[cfg(not(miri))]
    if NT {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
unsafe fn encode_impl_avx2<const URL: bool>(config: &Config, input: &[u8], dst_slice: &mut [u8]) {
    let len = input.len();
    let mut src = input.as_ptr();
    let dst_start = dst_slice.as_mut_ptr();
    let mut dst = dst_start;

    let k = encode_constants_avx2::<URL>();

    if len >= ENC_VEC {
        let rounds = (len - ENC_LEAD) / ENC_ROUND_IN;

        // Steady-state rounds read `src[4..28]`; the first has no 4 bytes to
        // its left, so it permutes its load down one dword instead.
        let first = unsafe { _mm256_loadu_si256(src.cast::<__m256i>()) };
        let first = _mm256_permutevar8x32_epi32(first, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        let out0 = encode_vec_avx2(first, &k);
        unsafe { _mm256_storeu_si256(dst.cast::<__m256i>(), out0) };
        src = unsafe { src.add(ENC_FIRST_ADVANCE) };
        dst = unsafe { dst.add(ENC_ROUND_OUT) };

        let mut remaining = rounds - 1;

        if remaining >= ENC_WIDE_MIN_ROUNDS {
            let wide = remaining - (remaining % ENC_UNROLL);
            // Every store is at `dst_start + 32 * n`, so one check covers all.
            if len >= nt_store_min() && dst_start.align_offset(16) == 0 {
                unsafe { encode_wide_avx2::<true, URL>(src, dst, wide, &k) };
            } else {
                unsafe { encode_wide_avx2::<false, URL>(src, dst, wide, &k) };
            }
            src = unsafe { src.add(ENC_ROUND_IN * wide) };
            dst = unsafe { dst.add(ENC_ROUND_OUT * wide) };
            remaining -= wide;
        }

        while remaining > 0 {
            let raw = unsafe { _mm256_loadu_si256(src.cast::<__m256i>()) };
            let chars = encode_vec_avx2(raw, &k);
            unsafe { _mm256_storeu_si256(dst.cast::<__m256i>(), chars) };

            src = unsafe { src.add(ENC_ROUND_IN) };
            dst = unsafe { dst.add(ENC_ROUND_OUT) };
            remaining -= 1;
        }

        // Repay the first round's short advance.
        src = unsafe { src.add(ENC_LEAD) };
    }

    let dst_off = unsafe { dst.offset_from(dst_start) }.cast_unsigned();
    unsafe { super::tail::encode(config, input, src, dst_slice, dst_off) };
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_slice_avx2(config: &Config, input: &[u8], dst_slice: &mut [u8]) {
    if config.alphabet.is_url_safe() {
        unsafe { encode_impl_avx2::<true>(config, input, dst_slice) };
    } else {
        unsafe { encode_impl_avx2::<false>(config, input, dst_slice) };
    }
}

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
unsafe fn decode_constants_avx2<const URL: bool>() -> DecodeConstantsAvx2 {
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
        lut_lo: unsafe { _mm256_loadu_si256(lut_lo.as_ptr().cast::<__m256i>()) },
        lut_hi,
        lut_roll,
        eq_char,
        eq_shift,
        pack_l1: unsafe { _mm256_loadu_si256(PACK_L1.as_ptr().cast::<__m256i>()) },
        pack_l2: unsafe { _mm256_loadu_si256(PACK_L2.as_ptr().cast::<__m256i>()) },
        pack_shuffle: unsafe { _mm256_loadu_si256(PACK_SHUFFLE.as_ptr().cast::<__m256i>()) },
        mask_nibble: _mm256_set1_epi8(0x0F),
    }
}

/// `URL` is a const parameter so the standard alphabet, whose `eq_shift` is
/// `-1`, drops the `vpand` from every vector.
#[target_feature(enable = "avx2")]
unsafe fn decode_impl_avx2<const URL: bool>(
    config: &Config,
    input: &[u8],
    dst_slice: &mut [u8],
) -> Result<usize, Error> {
    let len = input.len();
    let mut src = input.as_ptr();
    let dst_start = dst_slice.as_mut_ptr();
    let mut dst = dst_start;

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
    } = unsafe { decode_constants_avx2::<URL>() };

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

    macro_rules! pack_and_store {
        ($indices:expr, $dst_ptr:expr) => {{
            let m = _mm256_maddubs_epi16($indices, pack_l1);
            let p = _mm256_madd_epi16(m, pack_l2);
            let out = _mm256_shuffle_epi8(p, pack_shuffle);

            let lane_0 = _mm256_castsi256_si128(out);
            unsafe { _mm_storeu_si128($dst_ptr.cast::<__m128i>(), lane_0) };
            let lane_1 = _mm256_extracti128_si256(out, 1);
            unsafe { _mm_storeu_si128($dst_ptr.add(DEC_PACK_LANE_OFF).cast::<__m128i>(), lane_1) };
        }};
    }

    let safe_len = len.saturating_sub(DEC_LEAD);
    let block_wide = DEC_BLOCK_IN * DEC_UNROLL;
    let aligned_len_wide = safe_len - (safe_len % block_wide);
    let aligned_len_32 = safe_len - (safe_len % DEC_BLOCK_IN);
    let src_end_wide = unsafe { src.add(aligned_len_wide) };
    let src_end_32 = unsafe { src.add(aligned_len_32) };

    // Errors are accumulated and checked once after the loops; output written
    // before an `Err` is unspecified anyway.
    let mut err_acc = _mm256_setzero_si256();

    // Each vector goes all the way to its store before the next is loaded;
    // holding all of them live runs out of registers.
    while src < src_end_wide {
        for i in 0..DEC_UNROLL {
            let raw = unsafe { _mm256_loadu_si256(src.add(DEC_BLOCK_IN * i).cast::<__m256i>()) };
            let (indices, err) = decode_vec!(raw);
            err_acc = _mm256_or_si256(err_acc, err);
            let out = unsafe { dst.add(DEC_BLOCK_OUT * i) };
            pack_and_store!(indices, out);
        }

        src = unsafe { src.add(DEC_BLOCK_IN * DEC_UNROLL) };
        dst = unsafe { dst.add(DEC_BLOCK_OUT * DEC_UNROLL) };
    }

    while src < src_end_32 {
        let raw = unsafe { _mm256_loadu_si256(src.cast::<__m256i>()) };
        let (indices, err) = decode_vec!(raw);
        err_acc = _mm256_or_si256(err_acc, err);

        pack_and_store!(indices, dst);

        src = unsafe { src.add(DEC_BLOCK_IN) };
        dst = unsafe { dst.add(DEC_BLOCK_OUT) };
    }

    if _mm256_testz_si256(err_acc, err_acc) != 1 {
        return Err(Error::InvalidCharacter);
    }

    let dst_off = unsafe { dst.offset_from(dst_start) }.cast_unsigned();
    unsafe { super::tail::decode(config, input, src, dst_slice, dst_off) }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_slice_avx2(
    config: &Config,
    input: &[u8],
    dst_slice: &mut [u8],
) -> Result<usize, Error> {
    if config.alphabet.is_url_safe() {
        unsafe { decode_impl_avx2::<true>(config, input, dst_slice) }
    } else {
        unsafe { decode_impl_avx2::<false>(config, input, dst_slice) }
    }
}
