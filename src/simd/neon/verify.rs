//! NEON verification: the Miri coverage suite. Split out of the production
//! module purely to keep it lean.

use super::*;

#[cfg(all(test, miri))]
mod miri_neon_coverage {
    use super::*;
    use crate::simd::testutil::{check_decode, check_encode};
    use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE};

    fn enc(config: &Config, oracle: &impl base64::Engine, len: usize) {
        check_encode(config, oracle, encode_slice_neon, len);
    }
    fn dec(config: &Config, oracle: &impl base64::Engine, len: usize) {
        check_decode(config, oracle, decode_slice_neon, len);
    }

    const STD: Config = Config {
        alphabet: crate::alphabet::builtin(false),
        padding: true,
    };

    // Encoder vector loads need four bytes of read-ahead: entries are 16/52.
    #[test]
    fn miri_neon_encode_scalar_fallback() {
        enc(&STD, &STANDARD, 1); // < 16 -> pure scalar
        enc(&STD, &STANDARD, 15);
    }

    #[test]
    fn miri_neon_encode_single_vector_loop() {
        enc(&STD, &STANDARD, 16); // 1 loop
        enc(&STD, &STANDARD, 28); // 2 loops
        enc(&STD, &STANDARD, 17); // 1 loop + scalar
    }

    #[test]
    fn miri_neon_encode_quad_vector_loop() {
        enc(&STD, &STANDARD, 52); // 1 quad
        enc(&STD, &STANDARD, 100); // 2 quads
        enc(&STD, &STANDARD, 53); // 1 quad + scalar
        enc(&STD, &STANDARD, 64); // 1 quad + 1 single
    }

    #[test]
    fn miri_neon_encode_url_safe() {
        enc(
            &Config {
                alphabet: crate::alphabet::builtin(true),
                padding: true,
            },
            &URL_SAFE,
            50,
        );
    }

    // Encoded-input entries are 21 characters for single and 69 for quad.
    #[test]
    fn miri_neon_decode_scalar_fallback() {
        dec(&STD, &STANDARD, 3); // 4 chars
        dec(&STD, &STANDARD, 15); // 20 chars, just below the vector guard
    }

    #[test]
    fn miri_neon_decode_single_vector_loop() {
        dec(&STD, &STANDARD, 16); // 24 chars: 1 loop
        dec(&STD, &STANDARD, 28); // 40 chars: 2 loops
        dec(&STD, &STANDARD, 17); // 24 chars: 1 loop + scalar tail
    }

    #[test]
    fn miri_neon_decode_quad_vector_loop() {
        dec(&STD, &STANDARD, 52); // 72 chars: 1 quad
        dec(&STD, &STANDARD, 100); // 136 chars: 2 quads
        dec(&STD, &STANDARD, 53); // 72 chars: 1 quad + scalar tail
    }

    #[test]
    fn miri_neon_decode_url_safe() {
        let config = Config {
            alphabet: crate::alphabet::builtin(true),
            padding: false,
        };
        let input = b"-_-_-_-_-_-_-_-_"; // 16 bytes
        let mut dst = [0u8; 16];
        unsafe {
            decode_slice_neon(&config, input, &mut dst).unwrap();
        }
    }

    /// An invalid byte must be caught in every tier and the scalar tail.
    #[test]
    fn miri_neon_decode_error_detection() {
        let mut dst = [0u8; 128];
        for &(len, bad_at, where_) in &[
            (69, 63, "quad tier, last lane"),
            (21, 15, "single tier"),
            (69, 0, "quad tier, first byte"),
            (21, 20, "scalar tail"),
        ] {
            let mut input = vec![b'A'; len];
            input[bad_at] = b'$';
            let res = unsafe { decode_slice_neon(&STD, &input, &mut dst) };
            assert!(res.is_err(), "missed invalid byte in {where_}");
        }
    }

    #[test]
    fn miri_neon_roundtrip_standard() {
        for &len in &[12, 24, 48, 49, 60, 96] {
            enc(&STD, &STANDARD, len);
            dec(&STD, &STANDARD, len);
        }
    }

    #[test]
    fn miri_neon_encode_no_padding() {
        let config = Config {
            alphabet: crate::alphabet::builtin(false),
            padding: false,
        };
        for &len in &[1, 12, 13, 24, 48, 49] {
            enc(&config, &STANDARD_NO_PAD, len);
        }
    }

    #[test]
    fn miri_neon_decode_no_padding() {
        let config = Config {
            alphabet: crate::alphabet::builtin(false),
            padding: false,
        };
        for &len in &[3, 12, 13, 24, 48, 49] {
            dec(&config, &STANDARD_NO_PAD, len);
        }
    }

    #[test]
    fn miri_neon_decode_url_safe_padded() {
        dec(
            &Config {
                alphabet: crate::alphabet::builtin(true),
                padding: true,
            },
            &URL_SAFE,
            50,
        );
    }
}
