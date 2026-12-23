//! AVX2 hardware tests. Each skips on CPUs without AVX2.

use super::*;
use crate::simd::Avx2;
use crate::simd::testutil::{
    STD, all_configs, bytes, check_decode, check_encode, check_rejects_invalid, oracle_encode,
    padded_configs,
};

macro_rules! require_avx2 {
    () => {{
        let Some(avx2) = Avx2::get() else {
            eprintln!("skipping: no AVX2 on this machine");
            return;
        };
        avx2
    }};
}

/// Every length up to well past the wide-tier entry, plus large ones, for
/// every config.
#[test]
fn avx2_length_sweep() {
    let avx2 = require_avx2!();
    for config in all_configs() {
        for len in (0..=400).chain([1_000, 10_000, 100_000, 1_000_003]) {
            check_encode(&config, |c, i, d| encode_slice_avx2(avx2, c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_avx2(avx2, c, i, d), len);
        }
    }
}

/// The decode tables on every pair of bytes: the shift runs on 16-bit lanes, so
/// a byte's neighbour is part of its input. Valid pairs must decode to their
/// indices, and any other pair must leave one above 63.
#[test]
fn avx2_decode_tables_hold_for_every_byte_pair() {
    kernel! { "avx2" =>
        fn indices(alphabet: &Alphabet, input: [u8; 32]) -> [u8; 32] {
            cast(if alphabet.is_custom() {
                decode_vec_avx2(cast(input), &decode_constants_avx2::<true>(alphabet))
            } else {
                decode_vec_avx2(cast(input), &decode_constants_avx2::<false>(alphabet))
            })
        }
    }

    let avx2 = require_avx2!();
    for config in padded_configs() {
        let expected = config.alphabet.decode_table();
        for pair in 0..=u16::MAX {
            let pair = pair.to_le_bytes();
            let mut input = [0u8; 32];
            input.as_chunks_mut().0.fill(pair);

            let want = pair.map(|c| expected[usize::from(c)]);
            for got in indices(avx2, config.alphabet, input).as_chunks::<2>().0 {
                if want.iter().all(|&i| i < 64) {
                    assert_eq!(*got, want, "pair {pair:02x?}, {config:?}");
                } else {
                    assert!(got.iter().any(|&i| i > 63), "pair {pair:02x?}, {config:?}");
                }
            }
        }
    }
}

/// Malformed final groups get scalar's verdict: every pair of bytes as the
/// last two characters, which covers padding, nonzero trailing bits and
/// invalid characters, at every length modulo 4 and in every tier.
#[test]
fn avx2_decode_final_group_matches_scalar() {
    let avx2 = require_avx2!();
    for config in all_configs() {
        for len in [16, 17, 18, 19, 32, 33, 34, 35, 133, 134, 135, 136] {
            let mut input = vec![config.alphabet.as_bytes()[0]; len];
            let (mut vector_out, mut scalar_out) = (vec![0u8; 225], vec![0u8; 225]);
            for pair in 0..=u16::MAX {
                input[len - 2..].copy_from_slice(&pair.to_le_bytes());
                let estimate = len.div_ceil(4) * 3;
                let vector = decode_slice_avx2(avx2, &config, &input, &mut vector_out[..estimate]);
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
fn avx2_decode_leaves_the_rest_of_dst() {
    let avx2 = require_avx2!();
    for config in all_configs() {
        for len in 12..=400 {
            let input = bytes(len);
            let encoded = oracle_encode(&config, &input);
            let mut dst = vec![0xA5u8; encoded.len().div_ceil(4) * 3];
            let n = decode_slice_avx2(avx2, &config, encoded.as_bytes(), &mut dst);
            assert_eq!(n, Ok(len), "{config:?}");
            assert_eq!(dst[..len], input, "len {len}, {config:?}");
            assert!(
                dst[len..].iter().all(|&b| b == 0xA5),
                "len {len}, {config:?}"
            );
        }
    }
}

/// Every non-alphabet byte (including `>= 0x80`, which only the
/// sign of a selector catches) in the wide tier, the single vector and both
/// lanes of the last one. 700 bytes encode to 936 characters, two of them
/// padding: 896 in the wide tier, 32 in a single vector, then lanes from 904
/// and 920.
#[test]
fn avx2_decode_rejects_invalid_in_every_tier() {
    let avx2 = require_avx2!();
    for config in padded_configs() {
        check_rejects_invalid(
            &config,
            |c, i, d| decode_slice_avx2(avx2, c, i, d),
            700,
            &[
                0, 1, 31, 127, 128, 500, 895, 896, 903, 904, 919, 920, 933, 935,
            ],
        );
    }
}

#[test]
fn avx2_non_temporal_store_matches_regular_store() {
    // Two whole streaming blocks and a remainder.
    const ROUNDS: usize = 7 * ENC_AHEAD;
    const INPUT_LEN: usize = ENC_ROUND_IN * ROUNDS + 2 * ENC_WIDE_EDGE;
    const OUTPUT_LEN: usize = ENC_ROUND_OUT * ROUNDS;

    kernel! { "avx2" =>
        fn both(input: &[u8], regular: &mut [u8], stream: &mut [u8]) {
            encode_wide_avx2(input, regular, &encode_constants_avx2::<false>(STD.alphabet));
            encode_stream_avx2::<false>(STD.alphabet, input, stream);
        }
    }

    let avx2 = require_avx2!();

    let input = bytes(INPUT_LEN);
    let mut regular = vec![0u8; OUTPUT_LEN];
    let mut stream = vec![0u8; OUTPUT_LEN + 15];
    let stream_at = stream.as_ptr().align_offset(16);
    let stream = &mut stream[stream_at..stream_at + OUTPUT_LEN];

    both(avx2, &input, &mut regular, stream);
    assert_eq!(stream, regular);

    let rounds = &input[ENC_WIDE_EDGE..INPUT_LEN - ENC_WIDE_EDGE];
    assert_eq!(regular, oracle_encode(&STD, rounds).as_bytes());
}

/// The full kernel through its streaming gate. The gate scales with this
/// machine's LLC, so it is read at run time rather than assumed to be the
/// floor.
#[test]
fn avx2_encode_above_non_temporal_threshold() {
    let avx2 = require_avx2!();
    let gate = nt_store_min();
    if gate > 64 << 20 {
        eprintln!("skipping: streaming gate at {gate} bytes is too large to allocate");
        return;
    }

    // At the gate, and past it with wide, single and scalar work left over.
    let pool = bytes(gate + 4099);
    for len in [gate, gate + 4099] {
        let input = &pool[..len];
        for config in padded_configs() {
            let expected = oracle_encode(&config, input);
            for shift in [0usize, 1, 8, 16] {
                let mut dst = vec![0u8; expected.len() + shift];
                encode_slice_avx2(avx2, &config, input, &mut dst[shift..]);
                assert_eq!(
                    &dst[shift..],
                    expected.as_bytes(),
                    "len {len}, dst+{shift}, {config:?}"
                );
            }
        }
    }
}
