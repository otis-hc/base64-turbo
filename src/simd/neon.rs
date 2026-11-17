//! NEON kernels.
//!
//! Characters are mapped arithmetically from the RFC 4648 layout, so custom
//! alphabets are routed to scalar by the dispatcher. The helpers below stand in
//! for x86 primitives NEON lacks.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::{kernel, load, store};

use core::arch::aarch64::{
    int8x16_t, int16x8_t, int32x4_t, uint8x16_t, uint16x8_t, vaddq_s8, vandq_s8, vandq_u8,
    vandq_u16, vceqq_u8, vcgeq_u8, vcgtq_s8, vcleq_u8, vcombine_u16, vdupq_n_s8, vdupq_n_u8,
    vdupq_n_u16, vget_low_s8, vget_low_s16, vget_low_u8, vget_low_u16, vmaxvq_u8, vmull_high_s8,
    vmull_high_s16, vmull_high_u16, vmull_s8, vmull_s16, vmull_u16, vmulq_u16, vmvnq_u8, vorrq_s8,
    vorrq_u8, vorrq_u16, vpaddq_s16, vpaddq_s32, vqsubq_u8, vqtbl1q_s8, vqtbl1q_u8,
    vreinterpret_s8_u8, vreinterpretq_s8_u8, vreinterpretq_u8_s8, vreinterpretq_u8_s32,
    vreinterpretq_u8_u16, vreinterpretq_u16_u8, vshrn_n_u32, vshrq_n_u8,
};

#[cfg(test)]
mod tests;

/// `_mm_mulhi_epu16`.
#[inline]
#[target_feature(enable = "neon")]
fn vmulhq_u16(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    let lo = vshrn_n_u32::<16>(vmull_u16(vget_low_u16(a), vget_low_u16(b)));
    let hi = vshrn_n_u32::<16>(vmull_high_u16(a, b));
    vcombine_u16(lo, hi)
}

/// `_mm_maddubs_epi16`.
#[inline]
#[target_feature(enable = "neon")]
fn vmaddubs_s16(a: uint8x16_t, b: int8x16_t) -> int16x8_t {
    let prod_lo = vmull_s8(vreinterpret_s8_u8(vget_low_u8(a)), vget_low_s8(b));
    let prod_hi = vmull_high_s8(vreinterpretq_s8_u8(a), b);
    vpaddq_s16(prod_lo, prod_hi)
}

/// `_mm_madd_epi16`.
#[inline]
#[target_feature(enable = "neon")]
fn vmadd_s32(a: int16x8_t, b: int16x8_t) -> int32x4_t {
    let prod_lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
    let prod_hi = vmull_high_s16(a, b);
    vpaddq_s32(prod_lo, prod_hi)
}

kernel! { "neon" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_neon(config: &Config, input: &[u8], dst: &mut [u8]) {
        let len = input.len();
        // The next load starts at `input[i]` and its output at `dst[o]`.
        let (mut i, mut o) = (0, 0);

        let shuffle = load::<uint8x16_t>(&[1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10]);

        // Shift-by-multiply constants for the 6-bit field extraction.
        let mul_right_shift =
            load::<uint16x8_t>(&[0x0040, 0x0400, 0x0040, 0x0400, 0x0040, 0x0400, 0x0040, 0x0400]);
        let mul_left_shift =
            load::<uint16x8_t>(&[0x0010, 0x0100, 0x0010, 0x0100, 0x0010, 0x0100, 0x0010, 0x0100]);

        let mask_lo_6bits = vdupq_n_u16(0x003F);
        let mask_hi_6bits = vdupq_n_u16(0x3F00);

        let offset_base = vdupq_n_s8(65); // 'A'
        let set_25 = vdupq_n_s8(25);
        let delta_lower = vdupq_n_s8(6);
        let set_51 = vdupq_n_u8(51);

        let (sym_plus, sym_slash): (i8, i8) = if config.alphabet.is_url_safe() {
            (-88, -39)
        } else {
            (-90, -87)
        };

        let lut_offsets = load::<int8x16_t>(&[
            0, -75, -75, -75, -75, -75, -75, -75, -75, -75, -75, sym_plus, sym_slash, 0, 0, 0,
        ]);

        // 12 input bytes -> 16 characters.
        macro_rules! encode_vec {
            ($in_vec:expr) => {{
                let v = vqtbl1q_u8($in_vec, shuffle);
                let v_u16 = vreinterpretq_u16_u8(v);
                let lo = vmulq_u16(v_u16, mul_left_shift);
                let hi = vmulhq_u16(v_u16, mul_right_shift);
                let indices_u8 = vreinterpretq_u8_u16(vorrq_u16(
                    vandq_u16(lo, mask_hi_6bits),
                    vandq_u16(hi, mask_lo_6bits),
                ));

                // 'A' + index, +6 for lowercase, then a LUT fixes digits, 62 and 63.
                let indices_s8 = vreinterpretq_s8_u8(indices_u8);
                let mut char_val = vaddq_s8(indices_s8, offset_base);
                let gt25 = vcgtq_s8(indices_s8, set_25);
                char_val = vaddq_s8(char_val, vandq_s8(vreinterpretq_s8_u8(gt25), delta_lower));

                let offset_special = vqtbl1q_s8(lut_offsets, vqsubq_u8(indices_u8, set_51));
                vreinterpretq_u8_s8(vaddq_s8(char_val, offset_special))
            }};
        }

        // Each 16-byte load consumes 12, so stop 4 short of the end.
        let safe_len = len.saturating_sub(4);
        let end_48 = safe_len - safe_len % 48;
        let end_12 = safe_len - safe_len % 12;

        while i < end_48 {
            let v0 = encode_vec!(load::<uint8x16_t>(window(input, i)));
            let v1 = encode_vec!(load::<uint8x16_t>(window(input, i + 12)));
            let v2 = encode_vec!(load::<uint8x16_t>(window(input, i + 24)));
            let v3 = encode_vec!(load::<uint8x16_t>(window(input, i + 36)));

            store(window_mut(dst, o), v0);
            store(window_mut(dst, o + 16), v1);
            store(window_mut(dst, o + 32), v2);
            store(window_mut(dst, o + 48), v3);

            i += 48;
            o += 64;
        }

        while i < end_12 {
            store(window_mut(dst, o), encode_vec!(load::<uint8x16_t>(window(input, i))));
            i += 12;
            o += 16;
        }

        scalar::encode_slice(config, &input[i..], &mut dst[o..]);
    }
}

struct DecodeConstantsNeon {
    lut_hi_nibble: int8x16_t,
    sym_62: uint8x16_t,
    sym_63: uint8x16_t,
    delta_62: int8x16_t,
    delta_63: int8x16_t,
    range_0: uint8x16_t,
    range_9_end: uint8x16_t,
    range_a: uint8x16_t,
    range_z: uint8x16_t,
    range_lower_start: uint8x16_t,
    range_lower_end: uint8x16_t,
    pack_l1: int8x16_t,
    pack_l2: int16x8_t,
    pack_shuffle: uint8x16_t,
    mask_hi_nibble: uint8x16_t,
}

#[target_feature(enable = "neon")]
fn decode_constants_neon(config: &Config) -> DecodeConstantsNeon {
    // ASCII -> index delta by high nibble; 62 and 63 get a fixup below.
    let lut_hi_nibble =
        load::<int8x16_t>(&[0, 0, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0]);

    let (char_62, char_63) = if config.alphabet.is_url_safe() {
        (b'-', b'_')
    } else {
        (b'+', b'/')
    };
    let sym_62 = vdupq_n_u8(char_62);
    let sym_63 = vdupq_n_u8(char_63);

    let (fix_62, fix_63): (i8, i8) = if config.alphabet.is_url_safe() {
        (-2, 33)
    } else {
        (0, -3)
    };
    let delta_62 = vdupq_n_s8(fix_62);
    let delta_63 = vdupq_n_s8(fix_63);

    let range_0 = vdupq_n_u8(b'0');
    let range_9_end = vdupq_n_u8(b'9');
    let range_a = vdupq_n_u8(b'A');
    let range_z = vdupq_n_u8(b'Z');
    let range_lower_start = vdupq_n_u8(b'a');
    let range_lower_end = vdupq_n_u8(b'z');

    // 128-bit versions of the x86 `PACK_*` constants.
    let pack_l1 = load::<int8x16_t>(&[
        0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40,
        0x01,
    ]);
    let pack_l2 = load::<int16x8_t>(&[
        0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001,
    ]);
    let pack_shuffle = load::<uint8x16_t>(&[
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 0xFF, 0xFF, 0xFF, 0xFF,
    ]);

    let mask_hi_nibble = vdupq_n_u8(0x0F);

    DecodeConstantsNeon {
        lut_hi_nibble,
        sym_62,
        sym_63,
        delta_62,
        delta_63,
        range_0,
        range_9_end,
        range_a,
        range_z,
        range_lower_start,
        range_lower_end,
        pack_l1,
        pack_l2,
        pack_shuffle,
        mask_hi_nibble,
    }
}

kernel! { "neon" =>
/// Decodes `input` into `dst`, which must hold its
/// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
pub(crate) fn decode_slice_neon(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    // Characters every pass leaves after itself, so the tail covers the
    // 4-byte overhang of `pack_and_store!` within `decoded_len_estimate`.
    const DEC_LEAD: usize = 5;

    let len = input.len();
    // The next load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (0, 0);

    let DecodeConstantsNeon {
        lut_hi_nibble,
        sym_62,
        sym_63,
        delta_62,
        delta_63,
        range_0,
        range_9_end,
        range_a,
        range_z,
        range_lower_start,
        range_lower_end,
        pack_l1,
        pack_l2,
        pack_shuffle,
        mask_hi_nibble,
    } = decode_constants_neon(config);

    // Returns the indices and a nonzero byte if any character is invalid.
    macro_rules! decode_vec {
        ($input_vec:expr) => {{
            let hi = vandq_u8(vshrq_n_u8($input_vec, 4), mask_hi_nibble);
            let offset = vqtbl1q_s8(lut_hi_nibble, hi);
            let mut indices = vaddq_s8(vreinterpretq_s8_u8($input_vec), offset);

            let mask_62 = vceqq_u8($input_vec, sym_62);
            let mask_63 = vceqq_u8($input_vec, sym_63);
            let fix = vorrq_s8(
                vandq_s8(vreinterpretq_s8_u8(mask_62), delta_62),
                vandq_s8(vreinterpretq_s8_u8(mask_63), delta_63),
            );
            indices = vaddq_s8(indices, fix);

            let is_sym = vorrq_u8(mask_62, mask_63);
            let is_num = vandq_u8(
                vcgeq_u8($input_vec, range_0),
                vcleq_u8($input_vec, range_9_end),
            );
            let is_upper = vandq_u8(vcgeq_u8($input_vec, range_a), vcleq_u8($input_vec, range_z));
            let is_lower = vandq_u8(
                vcgeq_u8($input_vec, range_lower_start),
                vcleq_u8($input_vec, range_lower_end),
            );
            let is_valid = vorrq_u8(is_sym, vorrq_u8(is_num, vorrq_u8(is_upper, is_lower)));

            let err_any = vmaxvq_u8(vmvnq_u8(is_valid));

            (vreinterpretq_u8_s8(indices), err_any)
        }};
    }

    // Writes 16 bytes for 12 of output; the extra 4 are overwritten next.
    macro_rules! pack_and_store {
        ($indices:expr, $at:expr) => {{
            let m = vmaddubs_s16($indices, pack_l1);
            let p = vmadd_s32(m, pack_l2);
            let out = vqtbl1q_u8(vreinterpretq_u8_s32(p), pack_shuffle);
            store(window_mut(dst, $at), out);
        }};
    }

    let safe_len = len.saturating_sub(DEC_LEAD);
    let end_64 = safe_len - safe_len % 64;
    let end_16 = safe_len - safe_len % 16;

    while i < end_64 {
        let v0 = load::<uint8x16_t>(window(input, i));
        let v1 = load::<uint8x16_t>(window(input, i + 16));
        let v2 = load::<uint8x16_t>(window(input, i + 32));
        let v3 = load::<uint8x16_t>(window(input, i + 48));

        let (i0, e0) = decode_vec!(v0);
        let (i1, e1) = decode_vec!(v1);
        let (i2, e2) = decode_vec!(v2);
        let (i3, e3) = decode_vec!(v3);

        if (e0 | e1 | e2 | e3) != 0 {
            return Err(Error::InvalidCharacter);
        }

        pack_and_store!(i0, o);
        pack_and_store!(i1, o + 12);
        pack_and_store!(i2, o + 24);
        pack_and_store!(i3, o + 36);

        i += 64;
        o += 48;
    }

    while i < end_16 {
        let (idx, err) = decode_vec!(load::<uint8x16_t>(window(input, i)));

        if err != 0 {
            return Err(Error::InvalidCharacter);
        }

        pack_and_store!(idx, o);

        i += 16;
        o += 12;
    }

    Ok(o + scalar::decode_slice(config, &input[i..], &mut dst[o..])?)
}
}
