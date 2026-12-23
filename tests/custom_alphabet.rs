//! Custom-alphabet integration tests, checked against the `base64` crate's
//! `GeneralPurpose` engine built over the same alphabet.
#![allow(clippy::unwrap_used, clippy::expect_used, missing_docs)]

use base64::Engine as _;
use base64_turbo::{Alphabet, Engine, Error, STANDARD};
use rand::RngExt;

/// bcrypt/crypt(3): `.` and `/` at indices 0 and 1, digits after the letters.
/// Shares no character *position* with RFC 4648, so a kernel that fell back to
/// the built-in tables would fail on the first byte.
const BCRYPT_CHARS: &[u8; 64] = b"./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

static BCRYPT: Alphabet = match Alphabet::new(BCRYPT_CHARS) {
    Some(a) => a,
    None => unreachable!(),
};

static BCRYPT_PAD: Engine = Engine::custom(&BCRYPT, true);
static BCRYPT_NO_PAD: Engine = Engine::custom(&BCRYPT, false);

/// Reaches past `+`..=`z` at both ends, so NEON decodes it in scalar
/// and the other kernels use every row of their tables.
const WIDE_CHARS: &[u8; 64] = b"!ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789~";

static WIDE: Alphabet = match Alphabet::new(WIDE_CHARS) {
    Some(a) => a,
    None => unreachable!(),
};

static WIDE_PAD: Engine = Engine::custom(&WIDE, true);

fn oracle(chars: &[u8; 64], padding: bool) -> base64::engine::GeneralPurpose {
    let alphabet = base64::alphabet::Alphabet::new(core::str::from_utf8(chars).unwrap()).unwrap();
    let config = base64::engine::GeneralPurposeConfig::new()
        .with_encode_padding(padding)
        .with_decode_padding_mode(if padding {
            base64::engine::DecodePaddingMode::RequireCanonical
        } else {
            base64::engine::DecodePaddingMode::RequireNone
        });
    base64::engine::GeneralPurpose::new(&alphabet, config)
}

/// The slice APIs, so this file runs unchanged in a `no_std` build where the
/// allocating `encode`/`decode` are compiled out.
fn encode(engine: &Engine, input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; engine.encoded_len(input.len())];
    let written = engine.encode_slice(input, &mut out).unwrap();
    out.truncate(written);
    out
}

fn decode(engine: &Engine, input: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = vec![0u8; engine.decoded_len_estimate(input.len())];
    let written = engine.decode_slice(input, &mut out)?;
    out.truncate(written);
    Ok(out)
}

fn random_bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes);
    bytes
}

/// Lengths spanning every dispatch tier: the scalar-only shorts and the
/// AVX-512 masked/single/quad boundaries, plus sizes past the non-temporal
/// floor. The runtime gate scales with the LLC, so these do not necessarily
/// stream.
fn lengths() -> Vec<usize> {
    vec![
        0, 1, 2, 3, 4, 5, 47, 48, 49, 63, 64, 65, 191, 192, 193, 259, 1001, 600_000,
    ]
}

#[test]
fn custom_alphabet_matches_oracle() {
    for &(engine, chars, padding) in &[
        (BCRYPT_PAD, BCRYPT_CHARS, true),
        (BCRYPT_NO_PAD, BCRYPT_CHARS, false),
        (WIDE_PAD, WIDE_CHARS, true),
    ] {
        let reference = oracle(chars, padding);
        for len in lengths() {
            let input = random_bytes(len);
            let encoded = encode(&engine, &input);
            assert_eq!(
                encoded,
                reference.encode(&input).into_bytes(),
                "encode at len {len}"
            );
            assert_eq!(
                decode(&engine, &encoded).unwrap(),
                input,
                "decode at len {len}"
            );
        }
    }
}

/// The standard characters routed through the custom API must be
/// indistinguishable from the built-in engine: `Engine::custom` runs them on
/// the faster arithmetic kernels.
#[test]
fn standard_chars_via_custom_api_match_builtin() {
    static STD: Alphabet =
        match Alphabet::new(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") {
            Some(a) => a,
            None => unreachable!(),
        };
    static ENGINE: Engine = Engine::custom(&STD, true);

    for len in lengths() {
        let input = random_bytes(len);
        assert_eq!(
            encode(&ENGINE, &input),
            encode(&STANDARD, &input),
            "len {len}"
        );
    }
}

#[cfg(all(
    feature = "unstable",
    any(
        target_feature = "sse2",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    )
))]
#[test]
fn direct_kernels_preserve_custom_alphabets() {
    let input = b"custom alphabet regression";
    let expected = encode(&BCRYPT_PAD, input);
    let mut encoded = vec![0; BCRYPT_PAD.encoded_len(input.len())];
    let mut decoded = vec![0; BCRYPT_PAD.decoded_len_estimate(encoded.len())];

    #[cfg(target_feature = "sse2")]
    {
        type Encode = fn(&Engine, &[u8], &mut [u8]) -> Option<()>;
        type Decode = fn(&Engine, &[u8], &mut [u8]) -> Option<Result<usize, Error>>;
        for (encode, decode) in [
            (
                Engine::encode_ssse3 as Encode,
                Engine::decode_ssse3 as Decode,
            ),
            (Engine::encode_avx2, Engine::decode_avx2),
        ] {
            if encode(&BCRYPT_PAD, input, &mut encoded).is_some() {
                assert_eq!(encoded, expected);
                let written = decode(&BCRYPT_PAD, &encoded, &mut decoded).unwrap();
                assert_eq!(written, Ok(input.len()));
                assert_eq!(&decoded[..input.len()], input);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if BCRYPT_PAD.encode_neon(input, &mut encoded).is_some() {
        assert_eq!(encoded, expected);
        let written = BCRYPT_PAD.decode_neon(&encoded, &mut decoded).unwrap();
        assert_eq!(written, Ok(input.len()));
        assert_eq!(&decoded[..input.len()], input);
    }

    #[cfg(all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    ))]
    if BCRYPT_PAD.encode_simd128(input, &mut encoded).is_some() {
        assert_eq!(encoded, expected);
        let written = BCRYPT_PAD.decode_simd128(&encoded, &mut decoded).unwrap();
        assert_eq!(written, Ok(input.len()));
        assert_eq!(&decoded[..input.len()], input);
    }
}

#[test]
fn foreign_characters_are_rejected() {
    // `+` and `/` are absent from the bcrypt alphabet, and `.` from the
    // standard one, so each engine must reject the other's output whenever the
    // distinguishing characters appear.
    let input = b"\xfb\xff\xbe\x00\x3e\xf0";
    assert!(decode(&BCRYPT_PAD, &encode(&STANDARD, input)).is_err());
    assert!(decode(&STANDARD, &encode(&BCRYPT_PAD, input)).is_err());
}

#[test]
fn invalid_alphabets_are_rejected() {
    let cases: [(&[u8; 64], &str); 5] = [
        (
            b"AACDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            "duplicate character",
        ),
        (
            b"=BCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            "the padding character",
        ),
        (
            b"\xffBCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            "non-ASCII",
        ),
        (
            b" BCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            "whitespace",
        ),
        (
            b"\x00BCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            "a control byte",
        ),
    ];
    for (chars, why) in cases {
        assert!(Alphabet::new(chars).is_none(), "accepted {why}");
    }
}
