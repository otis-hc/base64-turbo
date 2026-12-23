//! AVX-512 VBMI hardware tests. Each skips on CPUs without VBMI.

use super::*;
use crate::simd::Avx512Vbmi;
use crate::simd::testutil::{
    BCRYPT, BCRYPT_NO_PAD, BUILTINS, STD, URL, bytes, check_decode_exact, check_encode,
    check_rejects_invalid, oracle_encode,
};

macro_rules! require_vbmi {
    () => {{
        let Some(vbmi) = Avx512Vbmi::get() else {
            eprintln!("skipping: host CPU lacks AVX-512-VBMI");
            return;
        };
        vbmi
    }};
}

/// Every length through all tiers and handoffs, plus large ones, for every
/// built-in config and a custom alphabet, decoding into exact buffers.
#[test]
fn hw_avx512_vbmi_length_sweep() {
    let vbmi = require_vbmi!();
    let configs = BUILTINS.into_iter().chain([BCRYPT, BCRYPT_NO_PAD]);
    for config in configs {
        for len in (0..=600).chain([1_000, 1_001, 4_099, 100_003]) {
            check_encode(
                &config,
                |c, i, d| encode_slice_avx512_vbmi(vbmi, c, i, d),
                len,
            );
            check_decode_exact(
                &config,
                |c, i, d| decode_slice_avx512_vbmi(vbmi, c, i, d),
                len,
            );
        }
    }
}

/// Every non-alphabet byte in every lane of a quad and at the edges of each
/// tier. 300 bytes encode to 400 characters: one quad, two single vectors, then
/// a tail of 16. 900 bytes take the alignment peel, 600 000 the prefetch loop.
#[test]
fn hw_avx512_vbmi_decode_rejects_invalid_in_every_tier() {
    let vbmi = require_vbmi!();
    for config in [STD, URL, BCRYPT] {
        let decode = |c: &Config, i: &[u8], d: &mut [u8]| decode_slice_avx512_vbmi(vbmi, c, i, d);
        check_rejects_invalid(
            &config,
            decode,
            300,
            &[0, 64, 128, 192, 255, 256, 319, 320, 383, 384, 399],
        );
        check_rejects_invalid(&config, decode, 900, &[0, 64, 128, 1_199]);
        check_rejects_invalid(&config, decode, 600_000, &[400_000]);
    }
}

/// The streaming tier on silicon, at the gate this machine's LLC selects,
/// across destination misalignments (odd ones take the encoder's skip).
#[test]
fn hw_avx512_vbmi_stream_tier_at_runtime_threshold() {
    let vbmi = require_vbmi!();
    let gate = super::nontemporal_min();
    if gate > 64 << 20 {
        eprintln!("skipping: streaming gate at {gate} bytes is too large to allocate");
        return;
    }

    let lengths = [gate - 1, gate, gate + 1, gate + 129];
    let pool = bytes(gate + 129);

    for off in [0usize, 1, 2, 8, 15, 16, 17, 30, 31] {
        for len in lengths {
            // The encoder gates on input bytes.
            let input = &pool[..len];
            let expected = oracle_encode(&STD, input);
            let mut dst = vec![0u8; expected.len() + off];
            encode_slice_avx512_vbmi(vbmi, &STD, input, &mut dst[off..]);
            assert_eq!(&dst[off..], expected.as_bytes(), "encode {len}, dst+{off}");

            // The decoder gates on characters: `len`, rounded down to a group.
            let plain = &pool[..len / 4 * 3];
            let encoded = oracle_encode(&STD, plain);
            let mut out = vec![0u8; plain.len() + off];
            let n = decode_slice_avx512_vbmi(vbmi, &STD, encoded.as_bytes(), &mut out[off..]);
            assert_eq!(n, Ok(plain.len()), "decode length {len}, dst+{off}");
            assert_eq!(&out[off..], plain, "decode {len}, dst+{off}");
        }
    }
}

/// Both alignment peels at every destination offset, in the plain and the
/// prefetching loops.
#[test]
fn hw_avx512_vbmi_align_peel_every_offset() {
    use rand::RngExt;

    let vbmi = require_vbmi!();
    let mut rng = rand::rng();

    for min in [ENC_ALIGN_MIN, ENC_PREFETCH.start] {
        let input = bytes(min + rng.random_range(0..ENC_QUAD_IN));
        let expected = oracle_encode(&STD, &input);
        for off in 0..64 {
            let mut dst = vec![0u8; expected.len() + off];
            encode_slice_avx512_vbmi(vbmi, &STD, &input, &mut dst[off..]);
            let len = input.len();
            assert!(
                &dst[off..] == expected.as_bytes(),
                "encode {len}, dst+{off}"
            );
        }
    }

    for min in [DEC_ALIGN_MIN, DEC_PREFETCH.start] {
        let plain = bytes((min + rng.random_range(0..DEC_QUAD_IN)).div_ceil(4) * 3);
        let encoded = oracle_encode(&STD, &plain);
        for off in 0..64 {
            let mut out = vec![0u8; plain.len() + off];
            let n = decode_slice_avx512_vbmi(vbmi, &STD, encoded.as_bytes(), &mut out[off..]);
            let chars = encoded.len();
            assert_eq!(n, Ok(plain.len()), "decode {chars} chars, dst+{off}");
            assert!(out[off..] == plain, "decode {chars} chars, dst+{off}");
        }
    }
}
