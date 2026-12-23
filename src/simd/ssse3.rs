//! SSSE3 kernels, for x86 CPUs without AVX2.
//!
//! The AVX2 algorithm on 128-bit vectors, in the loop shape of the SIMD128
//! kernels: 12 input bytes per 16-byte load, and overlapping vectors in place
//! of most scalar tail work. Custom alphabets take the same code with `CUSTOM`
//! set, as on AVX2.

use super::{DECODE_STD, DECODE_URL, window, window_mut};
use crate::{Alphabet, Config, Error, scalar};
use core::hint::black_box;
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_add_epi8, _mm_and_si128, _mm_avg_epu8, _mm_cmpgt_epi8, _mm_madd_epi16,
    _mm_maddubs_epi16, _mm_movemask_epi8, _mm_mullo_epi16, _mm_or_si128, _mm_set1_epi8,
    _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16, _mm_sub_epi8,
    _mm_subs_epu8, _mm_xor_si128,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_and_si128, _mm_avg_epu8, _mm_cmpgt_epi8, _mm_madd_epi16,
    _mm_maddubs_epi16, _mm_movemask_epi8, _mm_mullo_epi16, _mm_or_si128, _mm_set1_epi8,
    _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16, _mm_sub_epi8,
    _mm_subs_epu8, _mm_xor_si128,
};

#[cfg(test)]
mod tests;

/// As on [AVX2](super::avx2): `table[i]` for each byte `i < 16 * N` of `idx`,
/// from rows XOR-ed with the one before. `c16` is 16 in every byte.
#[inline]
#[target_feature(enable = "ssse3")]
fn lookup<const N: usize>(rows: &[__m128i; N], mut idx: __m128i, c16: __m128i) -> __m128i {
    let mut found = _mm_shuffle_epi8(rows[0], idx);
    for &row in &rows[1..] {
        idx = _mm_sub_epi8(idx, c16);
        found = _mm_xor_si128(found, _mm_shuffle_epi8(row, idx));
    }
    found
}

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
struct EncodeConstants<const CUSTOM: bool> {
    align_mul: __m128i,
    field_mask: __m128i,
    field_mul: __m128i,
    offsets: __m128i,
    c51: __m128i,
    c25: __m128i,
    /// The alphabet, for [`lookup`]; replaces the three above if `CUSTOM`.
    rows: [__m128i; 4],
    c16: __m128i,
}

#[target_feature(enable = "ssse3")]
fn encode_constants<const CUSTOM: bool>(alphabet: &Alphabet) -> EncodeConstants<CUSTOM> {
    EncodeConstants {
        // As on AVX2, `black_box` keeps these power-of-two multiplies from
        // becoming shift sequences.
        align_mul: black_box(_mm_set1_epi32(0x0010_0001)),
        field_mask: _mm_set1_epi32(0x003F_03F0),
        field_mul: black_box(_mm_set1_epi32(0x0100_0010)),
        offsets: cast(if alphabet.is_url_safe() {
            ENC_OFFSETS_URL
        } else {
            ENC_OFFSETS_STD
        }),
        c51: _mm_set1_epi8(51),
        c25: _mm_set1_epi8(25),
        rows: cast(*alphabet.encode_rows()),
        // Hidden, or LLVM subtracts from a fresh copy of the index for each row.
        c16: black_box(_mm_set1_epi8(16)),
    }
}

/// 12 bytes of a 16-byte load, picked by `shuffle`, -> 16 characters.
#[inline]
#[target_feature(enable = "ssse3")]
fn encode_vec<const CUSTOM: bool>(
    input: __m128i,
    shuffle: __m128i,
    k: &EncodeConstants<CUSTOM>,
) -> __m128i {
    let shuffled = _mm_shuffle_epi8(input, shuffle);
    let aligned = _mm_srli_epi16(_mm_mullo_epi16(shuffled, k.align_mul), 10);
    let fields = _mm_mullo_epi16(_mm_and_si128(shuffled, k.field_mask), k.field_mul);
    let indices = _mm_or_si128(aligned, fields);
    if CUSTOM {
        return lookup(&k.rows, indices, k.c16);
    }

    // Range 0 for indices 0..=25, 1 for 26..=51, then one each.
    let range = _mm_sub_epi8(
        _mm_subs_epu8(indices, k.c51),
        _mm_cmpgt_epi8(indices, k.c25),
    );
    _mm_add_epi8(indices, _mm_shuffle_epi8(k.offsets, range))
}

#[target_feature(enable = "ssse3")]
fn encode_impl<const CUSTOM: bool>(config: &Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    if len < 16 {
        return scalar::encode_slice(config, input, dst);
    }
    let k = encode_constants::<CUSTOM>(config.alphabet);
    let first_12: __m128i = cast(ENC_FIRST_12);

    let (mut i, mut o) = (0, 0);
    while i + 52 <= len {
        let src = window::<52>(input, i);
        let out = window_mut::<64>(dst, o);
        // All loads go before the stores, whose addresses they would wait on.
        let raw: [__m128i; 4] = [
            load(window(src, 0)),
            load(window(src, 12)),
            load(window(src, 24)),
            load(window(src, 36)),
        ];
        for (j, raw) in raw.into_iter().enumerate() {
            store(window_mut(out, 16 * j), encode_vec(raw, first_12, &k));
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
        if config.alphabet.is_custom() {
            encode_impl::<true>(config, input, dst);
        } else {
            encode_impl::<false>(config, input, dst);
        }
    }
}

/// Picks bytes 2, 1, 0 of each 32-bit lane: a quad's 24 bits, big-endian.
const PACK_SHUFFLE: [i8; 16] = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1];

/// Decode constants, built once per call; `lo` and `roll` are
/// [`DecodeTables`](super::DecodeTables).
struct DecodeConstants<const CUSTOM: bool> {
    lo: __m128i,
    roll: __m128i,
    mask_nibble: __m128i,
    /// Indices by character from the space on, `0xFF` if invalid, for
    /// [`lookup`]; replaces the three above if `CUSTOM`.
    rows: [__m128i; 6],
    c16: __m128i,
    pack_l1: __m128i,
    pack_l2: __m128i,
    pack_shuffle: __m128i,
}

#[target_feature(enable = "ssse3")]
fn decode_constants<const CUSTOM: bool>(alphabet: &Alphabet) -> DecodeConstants<CUSTOM> {
    let tables = if alphabet.is_url_safe() {
        DECODE_URL
    } else {
        DECODE_STD
    };
    DecodeConstants {
        lo: cast(tables.lo),
        roll: cast(tables.roll),
        mask_nibble: _mm_set1_epi8(0x0F),
        rows: cast(*alphabet.decode_rows()),
        // Hidden, or LLVM subtracts from a fresh copy of the index for each row.
        c16: black_box(_mm_set1_epi8(16)),
        pack_l1: _mm_set1_epi32(0x0140_0140),
        pack_l2: _mm_set1_epi32(0x0001_1000),
        pack_shuffle: cast(PACK_SHUFFLE),
    }
}

/// 16 characters -> their indices, above 63 where a character is invalid.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode_indices<const CUSTOM: bool>(input: __m128i, k: &DecodeConstants<CUSTOM>) -> __m128i {
    if CUSTOM {
        // The offset from the space, or 0, which is always invalid, for bytes
        // outside ASCII: flipping bit 7 puts them all below it.
        let flipped = _mm_xor_si128(input, _mm_set1_epi8(-0x80));
        return lookup(&k.rows, _mm_subs_epu8(flipped, _mm_set1_epi8(-0x60)), k.c16);
    }
    let hi_nibbles = _mm_and_si128(_mm_srli_epi16(input, 4), k.mask_nibble);
    let sum = _mm_add_epi8(_mm_shuffle_epi8(k.lo, input), hi_nibbles);
    let slot = _mm_avg_epu8(input, sum);
    _mm_add_epi8(input, _mm_shuffle_epi8(k.roll, slot))
}

/// 16 characters -> 12 bytes, in the low lanes, and their [`decode_indices`].
#[inline]
#[target_feature(enable = "ssse3")]
fn decode_vec<const CUSTOM: bool>(
    input: __m128i,
    k: &DecodeConstants<CUSTOM>,
) -> (__m128i, __m128i) {
    let indices = decode_indices(input, k);
    let quads = _mm_madd_epi16(_mm_maddubs_epi16(indices, k.pack_l1), k.pack_l2);
    (_mm_shuffle_epi8(quads, k.pack_shuffle), indices)
}

#[target_feature(enable = "ssse3")]
fn decode_impl<const CUSTOM: bool>(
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
    let k = decode_constants::<CUSTOM>(config.alphabet);

    // The indices are OR-ed together and checked once at the end.
    let mut seen = _mm_setzero_si128();
    let (mut i, mut o) = (0, 0);

    // Each store spills 4 bytes into the next vector's output, which a later
    // store rewrites.
    while i + 80 <= body {
        let src = window::<64>(input, i);
        let out = window_mut::<52>(dst, o);
        // Loads first, as in encode.
        let raw: [__m128i; 4] = [
            load(window(src, 0)),
            load(window(src, 16)),
            load(window(src, 32)),
            load(window(src, 48)),
        ];
        for (j, raw) in raw.into_iter().enumerate() {
            let (bytes, indices) = decode_vec(raw, &k);
            seen = _mm_or_si128(seen, indices);
            store(window_mut(out, 12 * j), bytes);
        }
        i += 64;
        o += 48;
    }
    while i + 32 <= body {
        let (bytes, indices) = decode_vec(load(window(input, i)), &k);
        seen = _mm_or_si128(seen, indices);
        store(window_mut(dst, o), bytes);
        i += 16;
        o += 12;
    }

    // At most two vectors left, each storing exactly its 12 bytes; the last
    // ends at `body`, rewriting part of the one before.
    while i < body {
        let at = i.min(body - 16);
        let (bytes, indices) = decode_vec(load(window(input, at)), &k);
        seen = _mm_or_si128(seen, indices);
        let bytes: [u8; 16] = cast(bytes);
        window_mut::<12>(dst, at / 4 * 3).copy_from_slice(&bytes[..12]);
        i = at + 16;
    }

    if _mm_movemask_epi8(_mm_cmpgt_epi8(seen, _mm_set1_epi8(63))) != 0
        || _mm_movemask_epi8(seen) != 0
    {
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
        if config.alphabet.is_custom() {
            decode_impl::<true>(config, input, dst)
        } else {
            decode_impl::<false>(config, input, dst)
        }
    }
}
