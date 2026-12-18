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
/// 936 characters: 14 blocks, one more ending at 932 and overlapping the
/// last, then the scalar quad. 40 bytes encode to 56: three quarters, one
/// more ending at 52 (the only one reading 48..52), then the scalar quad.
#[test]
fn neon_decode_rejects_invalid_in_every_tier() {
    for config in [STD, URL, BCRYPT] {
        let decode = |c: &Config, i: &[u8], d: &mut [u8]| decode_slice_neon(neon(), c, i, d);
        check_rejects_invalid(
            &config,
            decode,
            700,
            &[0, 63, 64, 867, 868, 895, 896, 931, 932, 935],
        );
        check_rejects_invalid(&config, decode, 40, &[0, 15, 16, 47, 48, 51, 55]);
    }
}
