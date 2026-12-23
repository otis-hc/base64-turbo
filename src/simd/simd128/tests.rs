//! SIMD128 tests, run under a wasm engine.

use super::*;
use crate::simd::testutil::{
    all_configs, check_decode_exact, check_encode, check_rejects_invalid, padded_configs,
};

#[test]
fn simd128_length_sweep() {
    for config in all_configs() {
        for len in (0..=400).chain([1_000, 10_000, 100_003]) {
            check_encode(&config, |c, i, d| encode_slice_simd128(c, i, d), len);
            check_decode_exact(&config, |c, i, d| decode_slice_simd128(c, i, d), len);
        }
    }
}

/// The decode tables: every byte value, through the vector path, agrees with
/// the scalar decoder on validity and value.
#[test]
fn simd128_decode_tables_match_scalar() {
    for config in padded_configs() {
        for byte in 0..=u8::MAX {
            let mut input = [byte; 24];
            input[16..].fill(config.alphabet.as_bytes()[0]);

            let mut vector_out = [0u8; 18];
            let mut scalar_out = [0u8; 18];
            let vector = decode_slice_simd128(&config, &input, &mut vector_out);
            let scalar = scalar::decode_slice(&config, &input, &mut scalar_out);

            assert_eq!(vector, scalar, "byte {byte:#04x}, {config:?}");
            if scalar.is_ok() {
                assert_eq!(vector_out, scalar_out, "byte {byte:#04x}, {config:?}");
            }
        }
    }
}

/// Every non-alphabet byte at the edges of each tier. 115 bytes encode to 156
/// characters: two blocks of 64, a vector of 16, one more ending at 152 and
/// overlapping the last, then the padded quad. 114 bytes end in a full quad,
/// which the last vector covers.
#[test]
fn simd128_decode_rejects_invalid_in_every_tier() {
    for config in padded_configs() {
        for (len, last) in [(115, 153), (114, 151)] {
            check_rejects_invalid(
                &config,
                |c, i, d| decode_slice_simd128(c, i, d),
                len,
                &[0, 48, 63, 64, 127, 128, 143, 144, last],
            );
        }
    }
}
