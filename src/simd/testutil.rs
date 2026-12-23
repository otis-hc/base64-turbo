//! Shared helpers for the per-kernel test suites. Each suite passes in its own
//! kernel; the inputs, oracle and checks are common.
//!
//! Which helpers are live depends on the target.
#![allow(dead_code)]
#![allow(clippy::trivially_copy_pass_by_ref)]

use crate::{Alphabet, Config, Error};
use base64::Engine as _;
use rand::seq::SliceRandom as _;

/// A kernel with its token bound: `|config, input, dst| kernel(token, config, input, dst)`.
pub(crate) trait EncodeFn: Fn(&Config, &[u8], &mut [u8]) {}
impl<F: Fn(&Config, &[u8], &mut [u8])> EncodeFn for F {}
pub(crate) trait DecodeFn: Fn(&Config, &[u8], &mut [u8]) -> Result<usize, Error> {}
impl<F: Fn(&Config, &[u8], &mut [u8]) -> Result<usize, Error>> DecodeFn for F {}

const fn config(alphabet: &'static Alphabet, padding: bool) -> Config {
    Config { alphabet, padding }
}

pub(crate) const STD: Config = config(&crate::alphabet::STANDARD_TABLE, true);
pub(crate) const URL: Config = config(&crate::alphabet::URL_SAFE_TABLE, true);
pub(crate) const STD_NO_PAD: Config = config(&crate::alphabet::STANDARD_TABLE, false);
pub(crate) const URL_NO_PAD: Config = config(&crate::alphabet::URL_SAFE_TABLE, false);
pub(crate) const BUILTINS: [Config; 4] = [STD, URL, STD_NO_PAD, URL_NO_PAD];

/// bcrypt/crypt(3): shares no character position with RFC 4648 and lacks `A`,
/// so a kernel that silently used a built-in table or filler fails on it.
static BCRYPT_ALPHABET: Alphabet =
    match Alphabet::new(b"./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") {
        Some(a) => a,
        None => unreachable!(),
    };
pub(crate) const BCRYPT: Config = config(&BCRYPT_ALPHABET, true);
pub(crate) const BCRYPT_NO_PAD: Config = config(&BCRYPT_ALPHABET, false);

/// A random alphabet out of all 93 characters allowed. Failures print it.
pub(crate) fn random_alphabet() -> &'static Alphabet {
    let mut chars: Vec<u8> = (b'!'..=b'~').filter(|&c| c != b'=').collect();
    chars.shuffle(&mut rand::rng());
    let alphabet = Alphabet::new(chars.first_chunk().expect("93 characters"));
    Box::leak(Box::new(alphabet.expect("valid alphabet")))
}

/// The built-in alphabets, bcrypt's and a random one, padded.
pub(crate) fn padded_configs() -> [Config; 4] {
    [STD, URL, BCRYPT, config(random_alphabet(), true)]
}

/// [`padded_configs`], with and without padding.
pub(crate) fn all_configs() -> [Config; 8] {
    let [a, b, c, d] = padded_configs();
    let no_pad = |c: Config| config(c.alphabet, false);
    [a, b, c, d, no_pad(a), no_pad(b), no_pad(c), no_pad(d)]
}

/// Seeded xorshift, not `rand`: a failing length reproduces exactly.
pub(crate) fn bytes(len: usize) -> Vec<u8> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_be_bytes()[0]
        })
        .collect()
}

/// The `base64` crate's encoding of `input` under `config`'s alphabet and padding.
pub(crate) fn oracle_encode(config: &Config, input: &[u8]) -> String {
    let chars = core::str::from_utf8(config.alphabet.as_bytes()).expect("alphabets are ASCII");
    let alphabet = base64::alphabet::Alphabet::new(chars).expect("valid alphabet");
    let engine_config =
        base64::engine::GeneralPurposeConfig::new().with_encode_padding(config.padding);
    base64::engine::GeneralPurpose::new(&alphabet, engine_config).encode(input)
}

/// Encodes `len` bytes into an exactly sized buffer and compares with the oracle.
pub(crate) fn check_encode(config: &Config, encode: impl EncodeFn, len: usize) {
    let input = bytes(len);
    let expected = oracle_encode(config, &input);
    let mut dst = vec![0u8; expected.len()];
    encode(config, &input, &mut dst);
    assert_eq!(dst, expected.as_bytes(), "encode, len {len}, {config:?}");
}

/// Decodes the oracle's encoding of `len` bytes into a `decoded_len_estimate`
/// buffer, the capacity the public API guarantees.
pub(crate) fn check_decode(config: &Config, decode: impl DecodeFn, len: usize) {
    let input = bytes(len);
    let encoded = oracle_encode(config, &input);
    let mut dst = vec![0u8; encoded.len().div_ceil(4) * 3];
    let result = decode(config, encoded.as_bytes(), &mut dst);
    assert!(
        result.is_ok(),
        "{result:?} on valid input, len {len}, {config:?}"
    );
    let n = result.unwrap();
    assert_eq!(&dst[..n], &input[..], "decode, len {len}, {config:?}");
}

/// As [`check_decode`], into a buffer of exactly the decoded length. For
/// kernels whose stores never overhang the output.
pub(crate) fn check_decode_exact(config: &Config, decode: impl DecodeFn, len: usize) {
    let input = bytes(len);
    let encoded = oracle_encode(config, &input);
    let mut dst = vec![0u8; len];
    let result = decode(config, encoded.as_bytes(), &mut dst);
    assert!(
        result.is_ok(),
        "{result:?} on valid input, len {len}, {config:?}"
    );
    let n = result.unwrap();
    assert_eq!(n, len, "exact decode length, {config:?}");
    assert_eq!(dst, input, "exact decode, len {len}, {config:?}");
}

/// Plants every non-alphabet byte at each of `positions` in the encoding of
/// `len` bytes; every one must be rejected.
pub(crate) fn check_rejects_invalid(
    config: &Config,
    decode: impl DecodeFn,
    len: usize,
    positions: &[usize],
) {
    let valid = oracle_encode(config, &bytes(len)).into_bytes();
    let alphabet = config.alphabet.as_bytes();
    let mut dst = vec![0u8; valid.len().div_ceil(4) * 3];

    for &pos in positions {
        for bad in (0..=u8::MAX).filter(|b| *b != b'=' && !alphabet.contains(b)) {
            let mut input = valid.clone();
            input[pos] = bad;
            assert_eq!(
                decode(config, &input, &mut dst),
                Err(Error::InvalidCharacter),
                "byte {bad:#04x} at {pos} accepted, {config:?}"
            );
        }
    }
}
