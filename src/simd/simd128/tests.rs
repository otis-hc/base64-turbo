//! SIMD128 tests, run under a wasm engine.

use super::*;
use crate::simd::testutil::{
    BUILTINS, STD, URL, check_decode, check_encode, check_rejects_invalid,
};

#[test]
fn simd128_length_sweep() {
    for config in BUILTINS {
        for len in (0..=400).chain([1_000, 10_000, 100_003]) {
            check_encode(&config, |c, i, d| encode_slice_simd128(c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_simd128(c, i, d), len);
        }
    }
}

/// The nibble tables: every byte value, through the vector path, agrees with
/// the scalar decoder on validity and value.
#[test]
fn simd128_decode_tables_match_scalar() {
    for config in [STD, URL] {
        for byte in 0..=u8::MAX {
            let mut input = [byte; 24];
            input[16..].fill(b'A');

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

/// Every non-alphabet byte at the edges of each tier. 100 bytes encode to
/// 136 characters: 8 quarters, one more ending at 132 and overlapping the
/// last, then the scalar quad.
#[test]
fn simd128_decode_rejects_invalid_in_every_tier() {
    for config in [STD, URL] {
        check_rejects_invalid(
            &config,
            |c, i, d| decode_slice_simd128(c, i, d),
            100,
            &[0, 15, 16, 127, 128, 131, 132, 135],
        );
    }
}
