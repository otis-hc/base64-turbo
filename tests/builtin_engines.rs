//! The built-in engines, checked against the `base64` crate.
#![allow(clippy::unwrap_used, clippy::expect_used, missing_docs)]

use base64::Engine as _;
use base64::engine::GeneralPurpose;
use base64::engine::general_purpose::{
    STANDARD as REF_STANDARD, STANDARD_NO_PAD as REF_STANDARD_NO_PAD, URL_SAFE as REF_URL_SAFE,
    URL_SAFE_NO_PAD as REF_URL_SAFE_NO_PAD,
};
use base64_turbo::{
    Engine, Error, STANDARD, STANDARD_NO_PAD, STANDARD_PAD_INDIFFERENT, URL_SAFE, URL_SAFE_NO_PAD,
};
use rand::RngExt;

const ENGINES: [(Engine, &GeneralPurpose); 4] = [
    (STANDARD, &REF_STANDARD),
    (STANDARD_NO_PAD, &REF_STANDARD_NO_PAD),
    (URL_SAFE, &REF_URL_SAFE),
    (URL_SAFE_NO_PAD, &REF_URL_SAFE_NO_PAD),
];

fn random_bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes);
    bytes
}

/// Every length up to 92 covers each kernel's thresholds and masked tails;
/// then the edges of every unrolled tier and a few multi-pass sizes.
fn lengths() -> Vec<usize> {
    (0..=92)
        .chain([
            95, 96, 97, 143, 144, 145, 191, 192, 193, 239, 240, 241, 383, 384, 385, 767, 768, 769,
            1024, 4095, 8192, 16383, 32768, 65535,
        ])
        .collect()
}

/// Encodes and decodes `input` through both the slice and allocating APIs.
#[track_caller]
fn assert_matches_reference(input: &[u8], engine: Engine, reference: &GeneralPurpose) {
    let expected = reference.encode(input);

    let mut encoded = vec![0u8; engine.encoded_len(input.len())];
    let written = engine.encode_slice(input, &mut encoded).unwrap();
    assert_eq!(&encoded[..written], expected.as_bytes(), "encode_slice");

    let mut decoded = vec![0u8; engine.decoded_len_estimate(expected.len())];
    let written = engine.decode_slice(&expected, &mut decoded).unwrap();
    assert_eq!(&decoded[..written], input, "decode_slice");

    #[cfg(feature = "std")]
    {
        assert_eq!(engine.encode(input), expected, "encode");
        assert_eq!(engine.decode(&expected).unwrap(), input, "decode");
    }
}

#[test]
fn matches_reference() {
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    for (engine, reference) in ENGINES {
        assert_matches_reference(&every_byte, engine, reference);
        for len in lengths() {
            assert_matches_reference(&random_bytes(len), engine, reference);
        }
    }
}

#[test]
fn rfc4648_test_vectors() {
    let vectors: [(&[u8], &str); 7] = [
        (b"", ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foo", "Zm9v"),
        (b"foob", "Zm9vYg=="),
        (b"fooba", "Zm9vYmE="),
        (b"foobar", "Zm9vYmFy"),
    ];
    let mut buf = [0u8; 8];
    for (plain, encoded) in vectors {
        let n = STANDARD.encode_slice(plain, &mut buf).unwrap();
        assert_eq!(&buf[..n], encoded.as_bytes());
        let n = STANDARD.decode_slice(encoded, &mut buf).unwrap();
        assert_eq!(&buf[..n], plain);
    }
}

#[test]
fn length_helpers() {
    for (engine, reference) in ENGINES {
        for len in 0..=64 {
            let encoded_len = reference.encode(random_bytes(len)).len();
            assert_eq!(engine.encoded_len(len), encoded_len, "{len} bytes");
            assert!(
                engine.decoded_len_estimate(encoded_len) >= len,
                "{len} bytes"
            );
        }
        // Only a fabricated length gets here; a real slice's 4/3 still fits.
        assert_eq!(engine.encoded_len(usize::MAX), usize::MAX);
        for len in [usize::MAX - 1, usize::MAX] {
            assert_eq!(engine.decoded_len_estimate(len), (usize::MAX / 4 + 1) * 3);
        }
    }
}

#[test]
fn buffer_too_small() {
    let input = b"Hello world";
    let encoded = b"SGVsbG8gd29ybGQ=";
    let mut buf = [0u8; 32];

    let short = STANDARD.encoded_len(input.len()) - 1;
    assert_eq!(
        STANDARD.encode_slice(input, &mut buf[..short]),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        STANDARD.encode_slice(input, &mut []),
        Err(Error::BufferTooSmall)
    );

    // The estimate is the requirement, even though this decodes to 11 bytes.
    let short = STANDARD.decoded_len_estimate(encoded.len()) - 1;
    assert_eq!(
        STANDARD.decode_slice(encoded, &mut buf[..short]),
        Err(Error::BufferTooSmall)
    );
}

#[test]
fn rejects_invalid_characters() {
    let mut buf = [0u8; 8];
    for input in ["Abc!", "Ab c", "Abc\0", "Abc-", "Abc_", "-___"] {
        assert_eq!(
            STANDARD.decode_slice(input, &mut buf),
            Err(Error::InvalidCharacter),
            "{input:?}"
        );
    }
    for input in ["+///", "A+B/"] {
        assert!(URL_SAFE.decode_slice(input, &mut buf).is_err(), "{input:?}");
    }
}

#[test]
fn rejects_bad_length_or_padding() {
    let mut buf = [0u8; 8];
    for input in [
        "A", "AA", "AAA", "AAAA=", "A===", "====", "TQ==AAAA", "TQ==!", "TR==", "TWF=",
    ] {
        assert!(STANDARD.decode_slice(input, &mut buf).is_err(), "{input:?}");
    }
    for input in ["A", "TQ==", "TR", "TWF"] {
        assert!(
            STANDARD_NO_PAD.decode_slice(input, &mut buf).is_err(),
            "{input:?}"
        );
    }
}

#[test]
fn pad_indifferent_accepts_both_forms() {
    let mut buf = [0u8; 3];
    for input in ["Zm8", "Zm8="] {
        let n = STANDARD_PAD_INDIFFERENT.decode_slice(input, &mut buf);
        assert_eq!(n, Ok(2), "{input:?}");
        assert_eq!(&buf[..2], b"fo");
    }
    assert!(
        STANDARD_PAD_INDIFFERENT
            .decode_slice("Zm=", &mut buf)
            .is_err()
    );
}

#[cfg(feature = "std")]
#[test]
fn std_apis() {
    use base64_turbo::{URL_SAFE_PAD_INDIFFERENT, decode, encode};

    assert_eq!(encode(b"hello"), "aGVsbG8=");
    assert_eq!(decode("aGVsbG8=").unwrap(), b"hello");
    assert_eq!(
        URL_SAFE_PAD_INDIFFERENT.decode("-_8").unwrap(),
        [0xFB, 0xFF]
    );

    let mut text = String::from("prefix:");
    STANDARD.encode_string(b"hi", &mut text);
    assert_eq!(text, "prefix:aGk=");

    let mut bytes = b"prefix:".to_vec();
    STANDARD.decode_vec("aGk=", &mut bytes).unwrap();
    assert_eq!(bytes, b"prefix:hi");
    assert_eq!(
        STANDARD.decode_vec("!!!!", &mut bytes),
        Err(Error::InvalidCharacter)
    );
    assert_eq!(bytes, b"prefix:hi", "a failed decode_vec must not append");
}

#[test]
fn error_messages() {
    assert_eq!(
        Error::InvalidLength.to_string(),
        "invalid Base64 input length"
    );
    assert_eq!(
        Error::InvalidCharacter.to_string(),
        "invalid character in Base64 input"
    );
    assert_eq!(
        Error::BufferTooSmall.to_string(),
        "destination buffer is too small"
    );
}

#[cfg(feature = "unstable")]
mod raw_kernels {
    use super::*;

    type Encode = fn(&Engine, &[u8], &mut [u8]) -> Option<()>;
    type Decode = fn(&Engine, &[u8], &mut [u8]) -> Option<Result<usize, Error>>;

    /// Every raw kernel of this architecture; each returns `None` where the
    /// CPU cannot run it.
    const KERNELS: &[(&str, Encode, Decode)] = &[
        (
            "scalar",
            |e, i, d| {
                e.encode_scalar(i, d);
                Some(())
            },
            |e, i, d| Some(e.decode_scalar(i, d)),
        ),
        #[cfg(target_feature = "sse2")]
        ("ssse3", Engine::encode_ssse3, Engine::decode_ssse3),
        #[cfg(target_feature = "sse2")]
        ("avx2", Engine::encode_avx2, Engine::decode_avx2),
        #[cfg(target_feature = "sse2")]
        (
            "avx512-vbmi",
            Engine::encode_avx512_vbmi,
            Engine::decode_avx512_vbmi,
        ),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        ("neon", Engine::encode_neon, Engine::decode_neon),
        #[cfg(all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        ))]
        ("simd128", Engine::encode_simd128, Engine::decode_simd128),
    ];

    /// Each raw kernel encodes like the reference, and decodes padded input
    /// as well as unpadded input on a pad-indifferent engine.
    #[test]
    fn match_reference() {
        // 1000 % 3 == 1, so the padded form ends in "==".
        let input = random_bytes(1000);
        let padded = REF_STANDARD.encode(&input);
        let unpadded = REF_STANDARD_NO_PAD.encode(&input);

        for &(name, encode, decode) in KERNELS {
            let mut encoded = vec![0u8; STANDARD.encoded_len(input.len())];
            if encode(&STANDARD, &input, &mut encoded).is_none() {
                continue;
            }
            assert_eq!(encoded, padded.as_bytes(), "{name}: encode");

            for (engine, encoded) in [
                (STANDARD, &padded),
                (STANDARD_PAD_INDIFFERENT, &padded),
                (STANDARD_PAD_INDIFFERENT, &unpadded),
            ] {
                let mut decoded = vec![0u8; engine.decoded_len_estimate(encoded.len())];
                let written = decode(&engine, encoded.as_bytes(), &mut decoded);
                assert_eq!(
                    written,
                    Some(Ok(input.len())),
                    "{name}: {} chars",
                    encoded.len()
                );
                assert_eq!(
                    &decoded[..input.len()],
                    input,
                    "{name}: decode {} chars",
                    encoded.len()
                );
            }
        }
    }
}
