//! WebAssembly SIMD128 kernels.
//!
//! An engine without SIMD rejects the whole module that holds one SIMD
//! instruction, so there is no runtime detection: these are compiled in where
//! the target or the `wasm-simd` feature enables `simd128`. Each function
//! enables it itself, so the feature needs no global flag; on wasm a
//! `target_feature` function is safe to call.
//! Characters are mapped arithmetically from the RFC 4648 layout, as on AVX2,
//! so custom alphabets are routed to scalar by the dispatcher.
//!
//! Every [`lookup`] index lies in 0..16, where `relaxed-simd`'s swizzle gives
//! the same bytes without the range fix-up engines add to `swizzle` on x86.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use core::hint::black_box;

use core::arch::wasm32::{
    i8x16, i8x16_add, i8x16_eq, i8x16_gt, i8x16_splat, i8x16_sub, i16x8_mul, i16x8_shl,
    i32x4_dot_i16x8, u8x16, u8x16_shr, u8x16_splat, u8x16_sub_sat, u16x8_shr, u16x8_splat,
    u32x4_extract_lane, u32x4_splat, u64x2, u64x2_extract_lane, v128, v128_and, v128_any_true,
    v128_or,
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

/// `table[i]` for each byte `i` of `idx`; every `i` must be below 16.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    core::arch::wasm32::i8x16_relaxed_swizzle(table, idx)
}

/// `table[i]` for each byte `i` of `idx`; every `i` must be below 16.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    core::arch::wasm32::i8x16_swizzle(table, idx)
}

/// [`encode_vec`]'s shuffle for the first 12 bytes of a 16-byte load; adding
/// `k <= 4` to every index picks the 12 bytes from `k` instead.
const ENC_FIRST_12: v128 = u8x16(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);

/// Character minus index for each of [`encode_vec`]'s ranges: `A`-`Z`,
/// `a`-`z`, ten times the digits, then indices 62 and 63.
const ENC_OFFSETS_STD: v128 = i8x16(
    65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 0, 0,
);
const ENC_OFFSETS_URL: v128 = i8x16(
    65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 0, 0,
);

/// 12 bytes of a 16-byte load, picked by `shuffle`, -> 16 characters.
///
/// `scale` is `[1, 16]` per 32-bit lane, hidden from LLVM by the caller: seen,
/// it becomes a per-lane shift, which wasm lacks, and is scalarized.
#[inline]
#[target_feature(enable = "simd128")]
fn encode_vec(input: v128, shuffle: v128, scale: v128, offsets: v128) -> v128 {
    // Lanes of 16 bits [b0:b1 | b1:b2] (big-endian within each). Scaling the
    // odd lanes by 16 puts both lanes' fields at bits 15..10 and 9..4.
    let x = i16x8_mul(lookup(input, shuffle), scale);
    let indices = v128_or(
        u16x8_shr(x, 10),
        v128_and(i16x8_shl(x, 4), u16x8_splat(0x3F00)),
    );
    // Range 0 for indices 0..=25, 1 for 26..=51, then one each.
    let range = i8x16_sub(
        u8x16_sub_sat(indices, u8x16_splat(51)),
        i8x16_gt(indices, i8x16_splat(25)),
    );
    i8x16_add(indices, lookup(offsets, range))
}

/// Encodes `input` into `dst`, which must hold its encoded length.
#[target_feature(enable = "simd128")]
pub(crate) fn encode_slice_simd128(config: &Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    if len < 16 {
        return scalar::encode_slice(config, input, dst);
    }
    let offsets = if config.alphabet.is_url_safe() {
        ENC_OFFSETS_URL
    } else {
        ENC_OFFSETS_STD
    };
    let scale = black_box(u32x4_splat(0x0010_0001));

    // 12 bytes a step, four a round (-25% time at 64 KiB in V8). Loads 12
    // apart share no 8-byte half, so LLVM keeps each `load` one `v128.load`.
    let (mut i, mut o) = (0, 0);
    while i + 52 <= len {
        let src = window::<52>(input, i);
        let out = window_mut::<64>(dst, o);
        for k in 0..4 {
            let v = encode_vec(load(window(src, 12 * k)), ENC_FIRST_12, scale, offsets);
            store(window_mut(out, 16 * k), v);
        }
        i += 48;
        o += 64;
    }
    while i + 16 <= len {
        let v = encode_vec(load(window(input, i)), ENC_FIRST_12, scale, offsets);
        store(window_mut(dst, o), v);
        i += 12;
        o += 16;
    }

    // The whole groups left, at most two steps. The last ends at `groups`,
    // overlapping the one before, and its load ends at `len`.
    let groups = len / 3 * 3;
    while i < groups {
        let start = i.min(groups - 12);
        let at = start.min(len - 16);
        #[allow(clippy::cast_possible_truncation)] // `start - at <= 4`
        let shuffle = i8x16_add(ENC_FIRST_12, u8x16_splat((start - at) as u8));
        let v = encode_vec(load(window(input, at)), shuffle, scale, offsets);
        store(window_mut(dst, start / 3 * 4), v);
        i = start + 12;
    }

    scalar::encode_slice(config, &input[groups..], &mut dst[groups / 3 * 4..]);
}

// Nibble validation after Wojciech Muła, as in the AVX2 kernel: a character
// is invalid where `DEC_LO[lo nibble] & DEC_HI[hi nibble]` is nonzero. Every
// low-nibble row has 0x10, which each high nibble without a valid character
// carries.
const DEC_LO_STD: v128 = u8x16(
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x1A, 0x1B, 0x1B, 0x1B, 0x1A,
);
const DEC_LO_URL: v128 = u8x16(
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x3B, 0x3B, 0x3A, 0x3B, 0x33,
);
const DEC_HI_STD: v128 = u8x16(
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
);
const DEC_HI_URL: v128 = u8x16(
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x20, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
);
/// Index minus character by high nibble; `/` is moved to slot 1.
const DEC_ROLL_STD: v128 = i8x16(0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0);
/// As [`DEC_ROLL_STD`]; `_` is moved to slot 13.
const DEC_ROLL_URL: v128 = i8x16(0, 0, 17, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, -32, 0, 0);

/// Picks bytes 2, 1, 0 of each 32-bit lane: a quad's 24 bits, big-endian.
const QUAD_BYTES: v128 = u8x16(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 3, 7, 11, 15);

/// 6-bit values `a`, `b` in each 16-bit lane -> `a << 6 | b`.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs(indices: v128) -> v128 {
    // The multipliers fit `i7`, where every engine gives the same result.
    core::arch::wasm32::i16x8_relaxed_dot_i8x16_i7x16(indices, u16x8_splat(0x0140))
}

/// 6-bit values `a`, `b` in each 16-bit lane -> `a << 6 | b`.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs(indices: v128) -> v128 {
    v128_or(u16x8_shr(indices, 8), u16x8_shr(i16x8_shl(indices, 8), 2))
}

/// Decodes 16 characters into 12 bytes, OR-ing invalid characters into `err`.
#[inline]
#[target_feature(enable = "simd128")]
fn decode_quarter<const URL: bool>(src: &[u8; 16], out: &mut [u8; 12], err: v128) -> v128 {
    let (lo_guard, hi_guard, roll, special) = if URL {
        (DEC_LO_URL, DEC_HI_URL, DEC_ROLL_URL, b'_')
    } else {
        (DEC_LO_STD, DEC_HI_STD, DEC_ROLL_STD, b'/')
    };
    let input = load(src);
    let hi = u8x16_shr(input, 4);
    let invalid = v128_and(
        lookup(lo_guard, v128_and(input, u8x16_splat(0x0F))),
        lookup(hi_guard, hi),
    );
    let eq = i8x16_eq(input, u8x16_splat(special));
    let shift = if URL {
        v128_and(eq, u8x16_splat(8))
    } else {
        eq
    };
    let indices = i8x16_add(input, lookup(roll, i8x16_add(hi, shift)));

    let quads = i32x4_dot_i16x8(merge_pairs(indices), u32x4_splat(0x0001_1000));
    let bytes = lookup(quads, QUAD_BYTES);
    *window_mut(out, 0) = u64x2_extract_lane::<0>(bytes).to_le_bytes();
    *window_mut(out, 8) = u32x4_extract_lane::<2>(bytes).to_le_bytes();
    v128_or(err, invalid)
}

#[target_feature(enable = "simd128")]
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

    // Errors are only gathered here and checked once at the end. The last
    // step ends at `body`, rewriting part of the one before.
    let mut err = u8x16_splat(0);
    let quarters = body / 16;
    let (src, _) = input[..quarters * 16].as_chunks::<16>();
    let (out, _) = dst[..quarters * 12].as_chunks_mut::<12>();
    for (src, out) in src.iter().zip(out) {
        err = decode_quarter::<URL>(src, out, err);
    }
    if !body.is_multiple_of(16) {
        let at = body - 16;
        err = decode_quarter::<URL>(window(input, at), window_mut(dst, at / 4 * 3), err);
    }

    if v128_any_true(err) {
        return Err(Error::InvalidCharacter);
    }

    let o = body / 4 * 3;
    Ok(o + scalar::decode_slice(config, &input[body..], &mut dst[o..])?)
}

/// Decodes `input` into `dst`, which must hold its
/// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
#[target_feature(enable = "simd128")]
pub(crate) fn decode_slice_simd128(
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
