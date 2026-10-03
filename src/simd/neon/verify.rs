//! NEON test suites. NEON has no Kani proofs; see the README.

use super::*;

#[cfg(all(test, miri))]
mod miri_neon_coverage {
    use super::*;
    use crate::simd::testutil::{STD, STD_NO_PAD, URL, URL_NO_PAD, check_decode, check_encode};

    fn enc(config: &Config, lens: &[usize]) {
        for &len in lens {
            check_encode(config, encode_slice_neon, len);
        }
    }

    fn dec(config: &Config, lens: &[usize]) {
        for &len in lens {
            check_decode(config, decode_slice_neon, len);
        }
    }

    /// Every tier and handoff, in raw byte lengths. Encode needs 4 bytes of
    /// read-ahead: single >= 16, quad >= 52. Decode, in characters: single >= 21,
    /// quad >= 69.
    #[test]
    fn miri_neon_tier_boundaries() {
        enc(
            &STD,
            &[1, 12, 15, 16, 17, 24, 28, 48, 49, 52, 53, 60, 64, 96, 100],
        );
        enc(&STD_NO_PAD, &[1, 12, 13, 24, 48, 49]);
        enc(&URL, &[50]);

        dec(
            &STD,
            &[3, 12, 15, 16, 17, 24, 28, 48, 49, 52, 53, 60, 96, 100],
        );
        dec(&STD_NO_PAD, &[3, 12, 13, 24, 48, 49]);
        dec(&URL, &[50]);

        // Only the two characters that differ from the standard alphabet.
        let mut dst = [0u8; 12];
        let n = unsafe { decode_slice_neon(&URL_NO_PAD, &b"-_".repeat(8), &mut dst) };
        assert_eq!(n, Ok(12));
        assert!(dst.chunks(3).all(|c| c == [0xFB, 0xFF, 0xBF]));
    }

    #[test]
    fn miri_neon_decode_error_detection() {
        let mut dst = [0u8; 128];
        for &(len, bad_at, tier) in &[
            (69, 0, "quad tier, first byte"),
            (69, 63, "quad tier, last lane"),
            (21, 15, "single tier"),
            (21, 20, "scalar tail"),
        ] {
            let mut input = vec![b'A'; len];
            input[bad_at] = b'$';
            let res = unsafe { decode_slice_neon(&STD, &input, &mut dst) };
            assert!(res.is_err(), "missed invalid byte in {tier}");
        }
    }
}

#[cfg(all(test, not(miri)))]
mod neon_hardware_coverage {
    use super::*;
    use crate::simd::testutil::{
        BUILTINS, STD, URL, check_decode, check_encode, check_rejects_invalid,
    };

    #[test]
    fn neon_length_sweep() {
        for config in BUILTINS {
            for len in (0..=400).chain([1_000, 10_000, 100_003]) {
                check_encode(&config, encode_slice_neon, len);
                check_decode(&config, decode_slice_neon, len);
            }
        }
    }

    /// Every non-alphabet byte at the edges of each tier. 700 bytes encode to
    /// 936 characters: 14 quads, two singles, then an 8-character scalar tail.
    #[test]
    fn neon_decode_rejects_invalid_in_every_tier() {
        for config in [STD, URL] {
            check_rejects_invalid(
                &config,
                decode_slice_neon,
                700,
                &[0, 63, 64, 895, 896, 911, 912, 927, 928, 935],
            );
        }
    }
}
