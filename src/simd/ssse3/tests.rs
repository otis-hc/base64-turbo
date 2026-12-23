//! SSSE3 hardware tests. Each skips on CPUs without SSSE3.

use super::*;
use crate::simd::Ssse3;
use crate::simd::testutil::{
    all_configs, check_decode, check_encode, check_rejects_invalid, padded_configs,
};

macro_rules! require_ssse3 {
    () => {{
        let Some(ssse3) = Ssse3::get() else {
            eprintln!("skipping: no SSSE3 on this machine");
            return;
        };
        ssse3
    }};
}

#[test]
fn ssse3_length_sweep() {
    let ssse3 = require_ssse3!();
    for config in all_configs() {
        for len in (0..=400).chain([1_000, 10_000, 100_003]) {
            check_encode(&config, |c, i, d| encode_slice_ssse3(ssse3, c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_ssse3(ssse3, c, i, d), len);
        }
    }
}

/// The decode tables: every byte value, through the vector path, agrees with
/// the scalar decoder on validity and value.
#[test]
fn ssse3_decode_tables_match_scalar() {
    let ssse3 = require_ssse3!();
    for config in padded_configs() {
        for byte in 0..=u8::MAX {
            let mut input = [byte; 24];
            input[16..].fill(config.alphabet.as_bytes()[0]);

            let mut vector_out = [0u8; 18];
            let mut scalar_out = [0u8; 18];
            let vector = decode_slice_ssse3(ssse3, &config, &input, &mut vector_out);
            let scalar = scalar::decode_slice(&config, &input, &mut scalar_out);

            assert_eq!(vector, scalar, "byte {byte:#04x}, {config:?}");
            if scalar.is_ok() {
                assert_eq!(vector_out, scalar_out, "byte {byte:#04x}, {config:?}");
            }
        }
    }
}

/// Every non-alphabet byte at the edges of each tier. 100 bytes encode to
/// 136 characters: a block of 4 vectors, 3 single ones, an exact one at 112,
/// another ending at 132 and overlapping it, then the scalar quad.
#[test]
fn ssse3_decode_rejects_invalid_in_every_tier() {
    let ssse3 = require_ssse3!();
    for config in padded_configs() {
        check_rejects_invalid(
            &config,
            |c, i, d| decode_slice_ssse3(ssse3, c, i, d),
            100,
            &[0, 63, 64, 111, 112, 127, 128, 131, 132, 135],
        );
    }
}
