//! NEON kernels, tuned on Neoverse V2 (Graviton4).
//!
//! Characters are translated with `tbl` lookups into tables built from the
//! alphabet, so custom alphabets run here too; decode needs every character
//! within `+`..=`z`. All memory traffic is single 16-byte vectors, with the
//! (de)interleaving done in registers: `cpu-dispatch` has no safe
//! `ld3`/`ld4`/`st3`, and on V2 the multi-register `st1` costs as much.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::{kernel, load, store};

use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x16x3_t, uint8x16x4_t, vandq_u8, vbslq_u8, vdupq_n_u8, vdupq_n_u16,
    vminvq_u8, vqtbl1q_u8, vqtbl3q_u8, vqtbl4q_u8, vqtbx1q_u8, vreinterpretq_u8_u16,
    vreinterpretq_u16_u8, vshlq_u16, vshrq_n_u8, vsliq_n_u8, vsubq_u8, vuzp1q_u8, vuzp2q_u8,
};

#[cfg(test)]
mod tests;

/// The first character decode translates; `tbl4` covers the next 64, `tbx1` 16 more.
const DECODE_START: u8 = b'+';

/// Decode table over `+`..=`z`: index `| 0xC0` for alphabet characters, 0 for
/// the rest, as `tbl` returns past the table. `None` if a character of `chars`
/// lies outside. [`pack`] ignores the flag bits.
#[allow(clippy::cast_possible_truncation)] // `i < 64`
pub(crate) const fn decode_table(chars: &[u8; 64]) -> Option<[u8; 80]> {
    let mut table = [0; 80];
    let mut i = 0;
    while i < 64 {
        let Some(at) = chars[i].checked_sub(DECODE_START) else {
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

/// [`encode_vec`]'s shuffle for the first 12 bytes of a 16-byte load.
const ENC_FIRST_12: [u8; 16] = [1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10];
/// As [`ENC_FIRST_12`], for the last 12.
const ENC_LAST_12: [u8; 16] = [5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14];

/// 12 bytes of a 16-byte load, picked by `shuffle`, -> 16 characters.
#[inline]
#[target_feature(enable = "neon")]
fn encode_vec(chars: uint8x16x4_t, input: uint8x16_t, shuffle: &[u8; 16]) -> uint8x16_t {
    // Lanes of 16 bits [b0:b1 | b1:b2] (big-endian within each); the four
    // fields are x >> 10, x >> 4, x >> 6 and x, taken from alternate bytes.
    let x = vreinterpretq_u16_u8(vqtbl1q_u8(input, load(shuffle)));
    let right = vshlq_u16(x, load::<int16x8_t>(&[-10, -6, -10, -6, -10, -6, -10, -6]));
    let left = vshlq_u16(x, load::<int16x8_t>(&[4, 8, 4, 8, 4, 8, 4, 8]));
    let fields = vbslq_u8(
        vreinterpretq_u8_u16(vdupq_n_u16(0xFF00)),
        vreinterpretq_u8_u16(left),
        vreinterpretq_u8_u16(right),
    );
    vqtbl4q_u8(chars, vandq_u8(fields, vdupq_n_u8(0x3F)))
}

kernel! { "neon" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_neon(config: &Config, input: &[u8], dst: &mut [u8]) {
        let chars = load::<uint8x16x4_t>(config.alphabet.as_bytes());

        let blocks = input.len() / 48;
        let (src, _) = input[..blocks * 48].as_chunks::<48>();
        let (out, _) = dst[..blocks * 64].as_chunks_mut::<64>();
        for (src, out) in src.iter().zip(out) {
            let v0 = encode_vec(chars, load(window(src, 0)), &ENC_FIRST_12);
            let v1 = encode_vec(chars, load(window(src, 12)), &ENC_FIRST_12);
            let v2 = encode_vec(chars, load(window(src, 24)), &ENC_FIRST_12);
            let v3 = encode_vec(chars, load(window(src, 32)), &ENC_LAST_12);

            store(window_mut(out, 0), v0);
            store(window_mut(out, 16), v1);
            store(window_mut(out, 32), v2);
            store(window_mut(out, 48), v3);
        }

        // The next load starts at `input[i]` and its output at `dst[o]`.
        let (mut i, mut o) = (blocks * 48, blocks * 64);
        // Each 16-byte load consumes 12, so stop 4 short of the end.
        while i + 16 <= input.len() {
            store(window_mut(dst, o), encode_vec(chars, load(window(input, i)), &ENC_FIRST_12));
            i += 12;
            o += 16;
        }

        scalar::encode_slice(config, &input[i..], &mut dst[o..]);
    }
}

/// 16 characters -> their [`decode_table`] entries.
#[inline]
#[target_feature(enable = "neon")]
fn decode_vec(lo: uint8x16x4_t, hi: uint8x16_t, input: uint8x16_t) -> uint8x16_t {
    let offset = vsubq_u8(input, vdupq_n_u8(DECODE_START));
    vqtbx1q_u8(vqtbl4q_u8(lo, offset), hi, vsubq_u8(offset, vdupq_n_u8(64)))
}

/// `st3`'s interleave as three `tbl3` shuffles: output byte `k` is byte
/// `k / 3` of plane `k % 3`.
#[allow(clippy::cast_possible_truncation)] // `k < 48`
const INTERLEAVE: [[u8; 16]; 3] = {
    let mut table = [[0; 16]; 3];
    let mut k = 0;
    while k < 48 {
        table[k / 16][k % 16] = ((k % 3) * 16 + k / 3) as u8;
        k += 1;
    }
    table
};

/// 64 6-bit values, bits 6 and 7 ignored, -> 48 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn pack(values: [uint8x16_t; 4]) -> [uint8x16_t; 3] {
    let [v0, v1, v2, v3] = values;
    // Planes of each quad's 1st, 2nd, 3rd and 4th value.
    let (even_01, odd_01) = (vuzp1q_u8(v0, v1), vuzp2q_u8(v0, v1));
    let (even_23, odd_23) = (vuzp1q_u8(v2, v3), vuzp2q_u8(v2, v3));
    let q0 = vuzp1q_u8(even_01, even_23);
    let q1 = vuzp1q_u8(odd_01, odd_23);
    let q2 = vuzp2q_u8(even_01, even_23);
    let q3 = vuzp2q_u8(odd_01, odd_23);

    let bytes = uint8x16x3_t(
        vsliq_n_u8(vshrq_n_u8(q1, 4), q0, 2),
        vsliq_n_u8(vshrq_n_u8(q2, 2), q1, 4),
        vsliq_n_u8(q3, q2, 6),
    );
    [
        vqtbl3q_u8(bytes, load(&INTERLEAVE[0])),
        vqtbl3q_u8(bytes, load(&INTERLEAVE[1])),
        vqtbl3q_u8(bytes, load(&INTERLEAVE[2])),
    ]
}

/// Decodes 64 characters into 48 bytes, AND-ing their table entries into `valid`.
#[inline]
#[target_feature(enable = "neon")]
fn decode_block(
    lo: uint8x16x4_t,
    hi: uint8x16_t,
    src: &[u8; 64],
    out: &mut [u8; 48],
    valid: uint8x16_t,
) -> uint8x16_t {
    let v0 = decode_vec(lo, hi, load(window(src, 0)));
    let v1 = decode_vec(lo, hi, load(window(src, 16)));
    let v2 = decode_vec(lo, hi, load(window(src, 32)));
    let v3 = decode_vec(lo, hi, load(window(src, 48)));

    let [b0, b1, b2] = pack([v0, v1, v2, v3]);
    store(window_mut(out, 0), b0);
    store(window_mut(out, 16), b1);
    store(window_mut(out, 32), b2);

    vandq_u8(valid, vandq_u8(vandq_u8(v0, v1), vandq_u8(v2, v3)))
}

kernel! { "neon" =>
/// Decodes `input` into `dst`, which must hold its
/// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate). Alphabets
/// without a [`decode_table`] run the scalar kernel.
pub(crate) fn decode_slice_neon(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    let Some(table) = config.alphabet.neon_decode_table() else {
        return scalar::decode_slice(config, input, dst);
    };
    let lo = load::<uint8x16x4_t>(window(table, 0));
    let hi = load::<uint8x16_t>(window(table, 64));

    // Errors are only gathered here and checked once at the end.
    let mut valid = vdupq_n_u8(0xFF);

    // Everything before the final quad, which may hold padding and is left
    // to scalar.
    let body = input.len().saturating_sub(1) / 4 * 4;
    let blocks = body / 64;
    let (src, _) = input[..blocks * 64].as_chunks::<64>();
    let (out, _) = dst[..blocks * 48].as_chunks_mut::<48>();
    for (src, out) in src.iter().zip(out) {
        valid = decode_block(lo, hi, src, out, valid);
    }

    // The next load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (blocks * 64, blocks * 48);
    if blocks > 0 && i < body {
        // One more block, ending at `body`; it rewrites some of the last.
        let at = body - 64;
        valid = decode_block(lo, hi, window(input, at), window_mut(dst, at / 4 * 3), valid);
        (i, o) = (body, body / 4 * 3);
    }

    // Short inputs only. Each writes 16 bytes for 12; leaving 5 characters
    // keeps the overhang within `decoded_len_estimate`.
    while i + 16 + 5 <= input.len() {
        let v = decode_vec(lo, hi, load(window(input, i)));
        valid = vandq_u8(valid, v);

        let zero = vdupq_n_u8(0);
        store(window_mut(dst, o), pack([v, zero, zero, zero])[0]);

        i += 16;
        o += 12;
    }

    if vminvq_u8(valid) < 0xC0 {
        return Err(Error::InvalidCharacter);
    }

    Ok(o + scalar::decode_slice(config, &input[i..], &mut dst[o..])?)
}
}
