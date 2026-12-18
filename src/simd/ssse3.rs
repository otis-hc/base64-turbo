//! SSSE3 kernels, for x86 CPUs without AVX2.
//!
//! The AVX2 algorithm on 128-bit vectors, in the loop shape of the SIMD128
//! kernels: 12 input bytes per 16-byte load, and overlapping vectors in place
//! of most scalar tail work. Characters are mapped arithmetically from the
//! RFC 4648 layout, so custom alphabets are routed to scalar by the dispatcher.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use core::hint::black_box;
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_add_epi8, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cmpgt_epi8,
    _mm_madd_epi16, _mm_maddubs_epi16, _mm_movemask_epi8, _mm_mullo_epi16, _mm_or_si128,
    _mm_set1_epi8, _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm_sub_epi8, _mm_subs_epu8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cmpgt_epi8,
    _mm_madd_epi16, _mm_maddubs_epi16, _mm_movemask_epi8, _mm_mullo_epi16, _mm_or_si128,
    _mm_set1_epi8, _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16,
    _mm_sub_epi8, _mm_subs_epu8,
};

#[cfg(test)]
mod tests;

/// [`encode_vec`]'s shuffle for the first 12 bytes of a 16-byte load; adding
/// `k <= 4` to every index picks the 12 bytes from `k` instead.
const ENC_FIRST_12: [u8; 16] = [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10];

/// Character minus index for each of [`encode_vec`]'s ranges: `A`-`Z`,
/// `a`-`z`, ten times the digits, then indices 62 and 63.
const ENC_OFFSETS_STD: [i8; 16] = [
    65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 0, 0,
];
const ENC_OFFSETS_URL: [i8; 16] = [
    65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 0, 0,
];

/// Encode constants, built once per call.
///
/// Reshuffle and single-LUT mapping after Alfred Klomp's `aklomp/base64` (BSD).
struct EncodeConstants {
    align_mul: __m128i,
    field_mask: __m128i,
    field_mul: __m128i,
    offsets: __m128i,
    c51: __m128i,
    c25: __m128i,
}

#[target_feature(enable = "ssse3")]
fn encode_constants<const URL: bool>() -> EncodeConstants {
    EncodeConstants {
        // As on AVX2, `black_box` keeps these power-of-two multiplies from
        // becoming shift sequences.
        align_mul: black_box(_mm_set1_epi32(0x0010_0001)),
        field_mask: _mm_set1_epi32(0x003F_03F0),
        field_mul: black_box(_mm_set1_epi32(0x0100_0010)),
        offsets: cast(if URL {
            ENC_OFFSETS_URL
        } else {
            ENC_OFFSETS_STD
        }),
        c51: _mm_set1_epi8(51),
        c25: _mm_set1_epi8(25),
    }
}

/// 12 bytes of a 16-byte load, picked by `shuffle`, -> 16 characters.
#[inline]
#[target_feature(enable = "ssse3")]
fn encode_vec(input: __m128i, shuffle: __m128i, k: &EncodeConstants) -> __m128i {
    let shuffled = _mm_shuffle_epi8(input, shuffle);
    let aligned = _mm_srli_epi16(_mm_mullo_epi16(shuffled, k.align_mul), 10);
    let fields = _mm_mullo_epi16(_mm_and_si128(shuffled, k.field_mask), k.field_mul);
    let indices = _mm_or_si128(aligned, fields);

    // Range 0 for indices 0..=25, 1 for 26..=51, then one each.
    let range = _mm_sub_epi8(
        _mm_subs_epu8(indices, k.c51),
        _mm_cmpgt_epi8(indices, k.c25),
    );
    _mm_add_epi8(indices, _mm_shuffle_epi8(k.offsets, range))
}

#[target_feature(enable = "ssse3")]
fn encode_impl<const URL: bool>(config: &Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    if len < 16 {
        return scalar::encode_slice(config, input, dst);
    }
    let k = encode_constants::<URL>();
    let first_12: __m128i = cast(ENC_FIRST_12);

    let (mut i, mut o) = (0, 0);
    while i + 52 <= len {
        let src = window::<52>(input, i);
        let out = window_mut::<64>(dst, o);
        for j in 0..4 {
            let v = encode_vec(load(window(src, 12 * j)), first_12, &k);
            store(window_mut(out, 16 * j), v);
        }
        i += 48;
        o += 64;
    }
    while i + 16 <= len {
        let v = encode_vec(load(window(input, i)), first_12, &k);
        store(window_mut(dst, o), v);
        i += 12;
        o += 16;
    }

    // Four or five whole groups left get one more vector, its load ending at
    // `len`; fewer are cheaper in scalar.
    if (len - i) / 3 >= 4 {
        let at = len - 16;
        #[allow(clippy::cast_possible_truncation)] // `i - at <= 4`
        let shuffle = _mm_add_epi8(first_12, _mm_set1_epi8((i - at) as i8));
        let v = encode_vec(load(window(input, at)), shuffle, &k);
        store(window_mut(dst, o), v);
        i += 12;
        o += 16;
    }

    scalar::encode_slice(config, &input[i..], &mut dst[o..]);
}

kernel! { "ssse3" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_ssse3(config: &Config, input: &[u8], dst: &mut [u8]) {
        if config.alphabet.is_url_safe() {
            encode_impl::<true>(config, input, dst);
        } else {
            encode_impl::<false>(config, input, dst);
        }
    }
}

/// A low-nibble validation row, complemented, as on AVX2: `andnot` then lets
/// the shuffle take the raw byte, and a byte `>= 0x80` is rejected unmasked.
const fn complement(row: [u8; 16]) -> [u8; 16] {
    let mut out = [0; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = !row[i];
        i += 1;
    }
    out
}

// Nibble validation after Wojciech Muła, tables shared with AVX2: a character
// is invalid where `DEC_LO[lo nibble] & DEC_HI[hi nibble]` is nonzero.
const DEC_LO_STD: [u8; 16] = complement([
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B, 0x1A,
]);
const DEC_LO_URL: [u8; 16] = complement([
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x3B, 0x3B, 0x3A, 0x3B, 0x33,
]);
const DEC_HI_STD: [u8; 16] = [
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
];
const DEC_HI_URL: [u8; 16] = [
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x20, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
];
/// Index minus character by high nibble; `/` is moved to slot 1.
const DEC_ROLL_STD: [i8; 16] = [0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0];
/// As [`DEC_ROLL_STD`]; `_` is moved to slot 13.
const DEC_ROLL_URL: [i8; 16] = [0, 0, 17, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, -32, 0, 0];

/// Picks bytes 2, 1, 0 of each 32-bit lane: a quad's 24 bits, big-endian.
const PACK_SHUFFLE: [i8; 16] = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1];

/// Decode constants, built once per call.
struct DecodeConstants {
    lut_lo: __m128i,
    lut_hi: __m128i,
    lut_roll: __m128i,
    eq_char: __m128i,
    eq_shift: __m128i,
    pack_l1: __m128i,
    pack_l2: __m128i,
    pack_shuffle: __m128i,
    mask_nibble: __m128i,
}

#[target_feature(enable = "ssse3")]
fn decode_constants<const URL: bool>() -> DecodeConstants {
    let (lut_lo, lut_hi, lut_roll, eq_char, eq_shift) = if URL {
        (DEC_LO_URL, DEC_HI_URL, DEC_ROLL_URL, b'_', 8)
    } else {
        (DEC_LO_STD, DEC_HI_STD, DEC_ROLL_STD, b'/', -1)
    };
    DecodeConstants {
        lut_lo: cast(lut_lo),
        lut_hi: cast(lut_hi),
        lut_roll: cast(lut_roll),
        eq_char: _mm_set1_epi8(eq_char.cast_signed()),
        eq_shift: _mm_set1_epi8(eq_shift),
        pack_l1: _mm_set1_epi32(0x0140_0140),
        pack_l2: _mm_set1_epi32(0x0001_1000),
        pack_shuffle: cast(PACK_SHUFFLE),
        mask_nibble: _mm_set1_epi8(0x0F),
    }
}

/// 16 characters -> 12 bytes, in the low lanes, and their error bits.
///
/// `URL` is a const parameter so the standard alphabet, whose `eq_shift` is
/// `-1`, drops an `and`.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode_vec<const URL: bool>(input: __m128i, k: &DecodeConstants) -> (__m128i, __m128i) {
    let hi_nibbles = _mm_and_si128(_mm_srli_epi16(input, 4), k.mask_nibble);
    let err = _mm_andnot_si128(
        _mm_shuffle_epi8(k.lut_lo, input),
        _mm_shuffle_epi8(k.lut_hi, hi_nibbles),
    );

    let eq = _mm_cmpeq_epi8(input, k.eq_char);
    let shift = if URL {
        _mm_and_si128(eq, k.eq_shift)
    } else {
        eq
    };
    let roll = _mm_shuffle_epi8(k.lut_roll, _mm_add_epi8(hi_nibbles, shift));
    let indices = _mm_add_epi8(input, roll);

    let quads = _mm_madd_epi16(_mm_maddubs_epi16(indices, k.pack_l1), k.pack_l2);
    (_mm_shuffle_epi8(quads, k.pack_shuffle), err)
}

#[target_feature(enable = "ssse3")]
fn decode_impl<const URL: bool>(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    // Everything before the final quad, which may hold padding and is left
    // to scalar.
    let body = input.len().saturating_sub(1) / 4 * 4;
    if body < 16 {
        return scalar::decode_slice(config, input, dst);
    }
    let k = decode_constants::<URL>();

    // Errors are only gathered here and checked once at the end.
    let mut err = _mm_setzero_si128();
    let (mut i, mut o) = (0, 0);

    // Each store spills 4 bytes into the next vector's output, which a later
    // store rewrites.
    while i + 80 <= body {
        let src = window::<64>(input, i);
        let out = window_mut::<52>(dst, o);
        for j in 0..4 {
            let (bytes, e) = decode_vec::<URL>(load(window(src, 16 * j)), &k);
            err = _mm_or_si128(err, e);
            store(window_mut(out, 12 * j), bytes);
        }
        i += 64;
        o += 48;
    }
    while i + 32 <= body {
        let (bytes, e) = decode_vec::<URL>(load(window(input, i)), &k);
        err = _mm_or_si128(err, e);
        store(window_mut(dst, o), bytes);
        i += 16;
        o += 12;
    }

    // At most two vectors left, each storing exactly its 12 bytes; the last
    // ends at `body`, rewriting part of the one before.
    while i < body {
        let at = i.min(body - 16);
        let (bytes, e) = decode_vec::<URL>(load(window(input, at)), &k);
        err = _mm_or_si128(err, e);
        let bytes: [u8; 16] = cast(bytes);
        window_mut::<12>(dst, at / 4 * 3).copy_from_slice(&bytes[..12]);
        i = at + 16;
    }

    if _mm_movemask_epi8(_mm_cmpeq_epi8(err, _mm_setzero_si128())) != 0xFFFF {
        return Err(Error::InvalidCharacter);
    }

    o = body / 4 * 3;
    Ok(o + scalar::decode_slice(config, &input[body..], &mut dst[o..])?)
}

kernel! { "ssse3" =>
    /// Decodes `input` into `dst`, which must hold its
    /// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
    pub(crate) fn decode_slice_ssse3(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        if config.alphabet.is_url_safe() {
            decode_impl::<true>(config, input, dst)
        } else {
            decode_impl::<false>(config, input, dst)
        }
    }
}
