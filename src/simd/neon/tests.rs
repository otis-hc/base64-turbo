//! NEON hardware tests.

use super::*;
use crate::simd::Neon;
use crate::simd::testutil::{
    BCRYPT, STD, URL, all_configs, bytes, check_decode, check_encode, check_rejects_invalid,
    oracle_encode,
};

fn neon() -> Neon {
    Neon::get().expect("NEON is enabled on every `aarch64` target these tests run")
}

/// Every length through no, one, two and more blocks, each with every tail.
#[test]
fn neon_length_sweep() {
    for config in all_configs().into_iter().chain([STD, BCRYPT]) {
        for len in (0..=400).chain([1_000, 10_000, 100_003]) {
            check_encode(&config, |c, i, d| encode_slice_neon(neon(), c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_neon(neon(), c, i, d), len);
        }
    }
}

/// Every byte translates to its index, or above 63 if it has none.
#[test]
fn neon_translate_covers_every_byte() {
    kernel! { "neon" =>
        fn indices(alphabet: &Alphabet, chars: [u8; 16]) -> [u8; 16] {
            let table = alphabet.neon_decode_table().expect("within `+`..=`z`");
            if alphabet.is_custom() {
                cast(translate(decode_constants::<true>(alphabet, table), cast(chars)))
            } else {
                cast(translate(decode_constants::<false>(alphabet, table), cast(chars)))
            }
        }
    }
    for config in [STD, URL, BCRYPT] {
        for c in 0..=u8::MAX {
            let got = indices(neon(), config.alphabet, [c; 16])[0];
            match config.alphabet.as_bytes().iter().position(|&a| a == c) {
                Some(index) => assert_eq!(usize::from(got), index, "{c:#04x}, {config:?}"),
                None => assert!(got > 63, "{c:#04x} -> {got}, {config:?}"),
            }
        }
    }
}

/// Malformed final groups get scalar's verdict: every pair of bytes as the
/// last two characters, which covers padding, nonzero trailing bits and
/// invalid characters, at every length modulo 4.
#[test]
fn neon_decode_final_group_matches_scalar() {
    for config in all_configs() {
        for len in [22, 23, 24, 25] {
            let mut input = vec![config.alphabet.as_bytes()[0]; len];
            let (mut vector_out, mut scalar_out) = ([0u8; 21], [0u8; 21]);
            for pair in 0..=u16::MAX {
                input[len - 2..].copy_from_slice(&pair.to_le_bytes());
                let estimate = len.div_ceil(4) * 3;
                let vector =
                    decode_slice_neon(neon(), &config, &input, &mut vector_out[..estimate]);
                let scalar = scalar::decode_slice(&config, &input, &mut scalar_out[..estimate]);
                assert_eq!(vector, scalar, "len {len}, {pair:#06x}, {config:?}");
                if let Ok(n) = scalar {
                    assert_eq!(vector_out[..n], scalar_out[..n], "len {len}, {pair:#06x}");
                }
            }
        }
    }
}

/// Decode writes nothing past the bytes it returns.
#[test]
fn neon_decode_leaves_the_rest_of_dst() {
    for config in all_configs() {
        for len in 12..=400 {
            let input = bytes(len);
            let encoded = oracle_encode(&config, &input);
            let mut dst = vec![0xA5u8; encoded.len().div_ceil(4) * 3];
            let n = decode_slice_neon(neon(), &config, encoded.as_bytes(), &mut dst);
            assert_eq!(n, Ok(len), "{config:?}");
            assert_eq!(dst[..len], input, "len {len}, {config:?}");
            assert!(
                dst[len..].iter().all(|&b| b == 0xA5),
                "len {len}, {config:?}"
            );
        }
    }
}

/// Every non-alphabet byte at the edges of each tier. 700 bytes encode to 936
/// characters, two of them padding: 14 blocks, the last two stored after the
/// loop, then vectors at 896 and 912, and the last one at 918. 40 bytes encode
/// to 56, with as much padding: vectors at 0, 16 and 32, and the last at 38.
#[test]
fn neon_decode_rejects_invalid_in_every_tier() {
    for config in [STD, URL, BCRYPT] {
        let decode = |c: &Config, i: &[u8], d: &mut [u8]| decode_slice_neon(neon(), c, i, d);
        check_rejects_invalid(
            &config,
            decode,
            700,
            &[
                0, 63, 64, 767, 768, 831, 832, 895, 896, 911, 912, 927, 928, 933, 935,
            ],
        );
        check_rejects_invalid(&config, decode, 40, &[0, 15, 16, 47, 48, 53, 55]);
    }
}
