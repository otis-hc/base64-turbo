//! NEON kernels, tuned on Neoverse V2 (Graviton4).
//!
//! Characters are translated with `tbl` lookups into the alphabet's own
//! tables, so custom alphabets run here too; decode needs every character
//! inside [`DECODE_WINDOW`]. All memory traffic is single 16-byte vectors:
//! on V2 the multi-register `st1`/`st3`/`st4` and `ld4` forms cost more than
//! (de)interleaving in registers.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::{kernel, load, store};

use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x16x3_t, uint8x16x4_t, vandq_u8, vbslq_u8, vdupq_n_u8, vdupq_n_u16,
    vmaxq_u8, vmaxvq_u8, vorrq_u8, vqtbl1q_u8, vqtbl3q_u8, vqtbl4q_u8, vqtbx1q_u8,
    vreinterpretq_u8_u16, vreinterpretq_u16_u8, vshlq_u16, vshrq_n_u8, vsliq_n_u8, vsubq_u8,
    vuzp1q_u8, vuzp2q_u8,
};

#[cfg(test)]
mod tests;

/// The characters decode translates: `tbl4` covers the first 64, `tbx1` the rest.
pub(crate) const DECODE_WINDOW: core::ops::Range<u8> = 0x2B..0x7B;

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

/// 16 characters -> their 6-bit values and window offsets. A character outside
/// the alphabet yields `0xFF` inside the window, or an offset past its length.
#[inline]
#[target_feature(enable = "neon")]
fn decode_vec(lo: uint8x16x4_t, hi: uint8x16_t, input: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    let offset = vsubq_u8(input, vdupq_n_u8(DECODE_WINDOW.start));
    let values = vqtbx1q_u8(vqtbl4q_u8(lo, offset), hi, vsubq_u8(offset, vdupq_n_u8(64)));
    (values, offset)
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

/// 64 6-bit values -> 48 bytes.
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

kernel! { "neon" =>
/// Decodes `input` into `dst`, which must hold its
/// [`decoded_len_estimate`](crate::Engine::decoded_len_estimate). Every
/// character of `config`'s alphabet must lie in [`DECODE_WINDOW`].
pub(crate) fn decode_slice_neon(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    // Characters every pass leaves after itself: the final quad, which may
    // hold padding, plus one so a single's 4-byte overhang fits within
    // `decoded_len_estimate`.
    const DEC_LEAD: usize = 5;

    let table = config.alphabet.decode_table();
    let start = usize::from(DECODE_WINDOW.start);
    let lo = load::<uint8x16x4_t>(window(table, start));
    let hi = load::<uint8x16_t>(window(table, start + 64));

    // Errors are only gathered here and checked once at the end.
    let (mut values_or, mut offset_max) = (vdupq_n_u8(0), vdupq_n_u8(0));

    let safe_len = input.len().saturating_sub(DEC_LEAD);
    let blocks = safe_len / 64;
    let (src, _) = input[..blocks * 64].as_chunks::<64>();
    let (out, _) = dst[..blocks * 48].as_chunks_mut::<48>();
    for (src, out) in src.iter().zip(out) {
        let (v0, f0) = decode_vec(lo, hi, load(window(src, 0)));
        let (v1, f1) = decode_vec(lo, hi, load(window(src, 16)));
        let (v2, f2) = decode_vec(lo, hi, load(window(src, 32)));
        let (v3, f3) = decode_vec(lo, hi, load(window(src, 48)));

        values_or = vorrq_u8(values_or, vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
        offset_max = vmaxq_u8(offset_max, vmaxq_u8(vmaxq_u8(f0, f1), vmaxq_u8(f2, f3)));

        let [b0, b1, b2] = pack([v0, v1, v2, v3]);
        store(window_mut(out, 0), b0);
        store(window_mut(out, 16), b1);
        store(window_mut(out, 32), b2);
    }

    // The next load starts at `input[i]` and its output at `dst[o]`.
    let (mut i, mut o) = (blocks * 64, blocks * 48);
    // Writes 16 bytes for 12 of output; the extra 4 are overwritten next.
    while i + 16 <= safe_len {
        let (v, f) = decode_vec(lo, hi, load(window(input, i)));
        values_or = vorrq_u8(values_or, v);
        offset_max = vmaxq_u8(offset_max, f);

        let zero = vdupq_n_u8(0);
        store(window_mut(dst, o), pack([v, zero, zero, zero])[0]);

        i += 16;
        o += 12;
    }

    let window_len = DECODE_WINDOW.end - DECODE_WINDOW.start;
    if vmaxvq_u8(values_or) >= 64 || vmaxvq_u8(offset_max) >= window_len {
        return Err(Error::InvalidCharacter);
    }

    Ok(o + scalar::decode_slice(config, &input[i..], &mut dst[o..])?)
}
}
