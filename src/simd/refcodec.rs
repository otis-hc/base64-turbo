//! A deliberately naive RFC 4648 codec: the oracle for the Kani kernel proofs.
//!
//! The scalar kernel's wide tables blow up into huge symbolic selects under
//! CBMC; this scans the alphabet per character instead, and shares no code
//! with any kernel. Models a padded config only.

use crate::Error;
use crate::alphabet::Alphabet;

/// Position of `b` in the alphabet.
fn sextet(chars: &[u8; 64], b: u8) -> Option<u32> {
    (0..64u32).find(|&i| chars[i as usize] == b)
}

/// RFC 4648 §4 encode, writing `4 * ceil(input.len() / 3)` bytes.
pub(crate) fn encode(alphabet: &Alphabet, input: &[u8], dst: &mut [u8]) {
    let chars = alphabet.as_bytes();
    let mut out = 0;

    for group in input.chunks(3) {
        let mut acc = 0u32;
        for (i, &b) in group.iter().enumerate() {
            acc |= u32::from(b) << (16 - 8 * i);
        }

        let emitted = group.len() + 1;
        for i in 0..emitted {
            dst[out + i] = chars[(acc >> (18 - 6 * i)) as usize & 63];
        }
        for i in emitted..4 {
            dst[out + i] = b'=';
        }
        out += 4;
    }
}

/// RFC 4648 decode with canonical padding (§3.5).
///
/// Only accept/reject and the bytes are meaningful; the error variant is not.
pub(crate) fn decode(alphabet: &Alphabet, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let chars = alphabet.as_bytes();

    if input.is_empty() {
        return Ok(0);
    }
    if !input.len().is_multiple_of(4) {
        return Err(Error::InvalidLength);
    }

    let groups = input.len() / 4;
    let mut out = 0;

    for (g, group) in input.chunks(4).enumerate() {
        let pad = match (group[2], group[3]) {
            (b'=', b'=') => 2,
            (_, b'=') => 1,
            _ => 0,
        };
        if pad > 0 && g + 1 != groups {
            return Err(Error::InvalidLength);
        }

        let mut acc = 0u32;
        for (i, &c) in group.iter().take(4 - pad).enumerate() {
            match sextet(chars, c) {
                Some(s) => acc |= s << (18 - 6 * i),
                None => return Err(Error::InvalidCharacter),
            }
        }

        // Bits below the emitted bytes must be zero.
        if acc & ((1 << (8 * pad)) - 1) != 0 {
            return Err(Error::InvalidCharacter);
        }

        let bytes = acc.to_be_bytes();
        dst[out..out + 3 - pad].copy_from_slice(&bytes[1..4 - pad]);
        out += 3 - pad;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use crate::alphabet::builtin;
    use rand::RngExt;

    /// The oracle agrees with the scalar kernel, including on rejections.
    #[test]
    fn agrees_with_scalar_kernel() {
        let mut rng = rand::rng();

        for url_safe in [false, true] {
            let alphabet = builtin(url_safe);
            let config = Config {
                alphabet,
                padding: true,
            };

            for len in 0..512usize {
                let input: Vec<u8> = (0..len).map(|_| rng.random()).collect();

                let mut want = vec![0u8; len.div_ceil(3) * 4];
                let mut got = vec![0u8; want.len()];
                crate::scalar::encode_slice(&config, &input, &mut want);
                encode(alphabet, &input, &mut got);
                assert_eq!(got, want, "encode disagrees at len {len}");

                // Progressively corrupt the valid encoding.
                let mut chars = got.clone();
                for _ in 0..8 {
                    if !chars.is_empty() {
                        let i = rng.random_range(0..chars.len());
                        chars[i] = match rng.random_range(0..3) {
                            0 => b'=',
                            1 => rng.random(),
                            _ => alphabet.as_bytes()[rng.random_range(0..64)],
                        };
                    }

                    let cap = chars.len() / 4 * 3;
                    let mut want = vec![0u8; cap];
                    let mut got = vec![0u8; cap];
                    let want_res = crate::scalar::decode_slice(&config, &chars, &mut want);
                    let got_res = decode(alphabet, &chars, &mut got);

                    match want_res {
                        Ok(n) => {
                            assert_eq!(got_res, Ok(n), "oracle rejected {chars:?}");
                            assert_eq!(got[..n], want[..n], "decode disagrees on {chars:?}");
                        }
                        Err(_) => assert!(got_res.is_err(), "oracle accepted {chars:?}"),
                    }
                }
            }
        }
    }
}
