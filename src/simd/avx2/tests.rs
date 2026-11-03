//! AVX2 hardware tests. Each skips on CPUs without AVX2.

use super::*;
use crate::cpu::Avx2;
use crate::simd::testutil::{
    BUILTINS, STD, URL, bytes, check_decode, check_encode, check_rejects_invalid, oracle_encode,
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
/// every built-in config.
#[test]
fn avx2_length_sweep() {
    let avx2 = require_avx2!();
    for config in BUILTINS {
        for len in (0..=400).chain([1_000, 10_000, 100_000, 1_000_003]) {
            check_encode(&config, |c, i, d| encode_slice_avx2(avx2, c, i, d), len);
            check_decode(&config, |c, i, d| decode_slice_avx2(avx2, c, i, d), len);
        }
    }
}

/// The hand-derived nibble LUTs: every byte value, through the vector path,
/// agrees with the scalar decoder on validity and value.
#[test]
fn avx2_decode_lut_matches_scalar() {
    let avx2 = require_avx2!();
    for config in [STD, URL] {
        for byte in 0..=u8::MAX {
            let mut input = [byte; 36];
            input[32..].copy_from_slice(b"AAAA");

            let mut avx2_out = [0u8; 27];
            let mut scalar_out = [0u8; 24];
            let vector = decode_slice_avx2(avx2, &config, &input, &mut avx2_out);
            let scalar = crate::scalar::decode_slice(&config, &input[..32], &mut scalar_out);

            match scalar {
                Ok(n) => {
                    assert_eq!(vector, Ok(n + 3), "byte {byte:#04x}, {config:?}");
                    assert_eq!(avx2_out[..n], scalar_out[..n], "byte {byte:#04x}");
                }
                Err(e) => assert_eq!(vector, Err(e), "byte {byte:#04x}, {config:?}"),
            }
        }
    }
}

/// Every non-alphabet byte (including `>= 0x80`, which only the
/// high-nibble guard catches) in the wide tier, the single tier and the
/// scalar tail. 700 bytes encode to 936 characters.
#[test]
fn avx2_decode_rejects_invalid_in_every_tier() {
    let avx2 = require_avx2!();
    for config in [STD, URL] {
        check_rejects_invalid(
            &config,
            |c, i, d| decode_slice_avx2(avx2, c, i, d),
            700,
            &[0, 1, 31, 127, 128, 500, 895, 927, 935],
        );
    }
}

#[test]
fn avx2_non_temporal_store_matches_regular_store() {
    const ROUNDS: usize = ENC_UNROLL;
    const INPUT_LEN: usize = ENC_ROUND_IN * ROUNDS + (ENC_VEC - ENC_ROUND_IN);
    const OUTPUT_LEN: usize = ENC_ROUND_OUT * ROUNDS;

    #[target_feature(enable = "avx2")]
    fn both(input: &[u8], regular: &mut [u8], stream: &mut [u8]) {
        let k = encode_constants_avx2::<false>();
        encode_wide_avx2::<false>(input, regular, &k);
        encode_wide_avx2::<true>(input, stream, &k);
    }

    let _ = require_avx2!();

    let input = bytes(INPUT_LEN);
    let mut regular = vec![0u8; OUTPUT_LEN + 15];
    let mut stream = vec![0u8; OUTPUT_LEN + 15];
    let regular_at = regular.as_ptr().align_offset(16);
    let stream_at = stream.as_ptr().align_offset(16);
    let regular = &mut regular[regular_at..regular_at + OUTPUT_LEN];
    let stream = &mut stream[stream_at..stream_at + OUTPUT_LEN];

    #[allow(unsafe_code, reason = "enters a target-feature function")]
    // SAFETY: AVX2 was just detected.
    unsafe {
        both(&input, regular, stream);
    }
    assert_eq!(stream, regular);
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
        for config in [STD, URL] {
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
