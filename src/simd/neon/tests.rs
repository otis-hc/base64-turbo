//! NEON hardware tests.

use super::*;
use crate::simd::Neon;
use crate::simd::testutil::{
    BCRYPT, BCRYPT_NO_PAD, BUILTINS, STD, URL, check_decode, check_encode, check_rejects_invalid,
};

fn neon() -> Neon {
    Neon::get().expect("NEON is enabled on every `aarch64` target these tests run")
}

#[test]
fn neon_length_sweep() {
    for config in BUILTINS.into_iter().chain([BCRYPT, BCRYPT_NO_PAD]) {
        for len in (0..=400).chain([1_000, 10_000, 100_003]) {
            check_encode(&config, |c, i, d| encode_slice_neon(neon(), c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_neon(neon(), c, i, d), len);
        }
    }
}

/// Every non-alphabet byte at the edges of each tier. 700 bytes encode to
/// 936 characters: 14 quads, two singles, then an 8-character scalar tail.
#[test]
fn neon_decode_rejects_invalid_in_every_tier() {
    for config in [STD, URL, BCRYPT] {
        check_rejects_invalid(
            &config,
            |c, i, d| decode_slice_neon(neon(), c, i, d),
            700,
            &[0, 63, 64, 895, 896, 911, 912, 927, 928, 935],
        );
    }
}
