//! Table-driven scalar kernels, in safe Rust.
//!
//! Both are bound by loads, so the tables are widened to cut lookups:
//!
//! * encode: one 4096-entry table maps 12 input bits to their two characters.
//! * decode: four 256-entry tables carry each character's position shift, so a
//!   group is four loads OR-ed together, and an invalid character (`u32::MAX`)
//!   pushes the OR past 24 bits.

#![forbid(unsafe_code)]
#![allow(clippy::trivially_copy_pass_by_ref)]

use crate::{Config, Error};

/// Largest value a valid 4-character group can OR to.
const GROUP_MAX: u32 = 0x00FF_FFFF;

/// The four characters for the 24-bit group `n`.
#[inline]
fn encode_group(pairs: &[u16; 4096], n: usize) -> [u8; 4] {
    (u32::from(pairs[n >> 12]) | (u32::from(pairs[n & 0xFFF]) << 16)).to_le_bytes()
}

/// Encodes a 6-byte block. Two overlapping big-endian `u32` loads, one per
/// group, compile to plain 32-bit loads.
#[inline]
fn encode_block(pairs: &[u16; 4096], chunk: &[u8; 6], out: &mut [u8; 8]) {
    let a = u32::from_be_bytes(chunk.first_chunk::<4>().copied().unwrap_or_default());
    let b = u32::from_be_bytes(chunk.last_chunk::<4>().copied().unwrap_or_default());
    out[0..4].copy_from_slice(&encode_group(pairs, (a >> 8) as usize));
    out[4..8].copy_from_slice(&encode_group(pairs, (b & 0x00FF_FFFF) as usize));
}

/// Encodes `input` into `dst`, which must be at least the encoded length.
///
/// # Panics
///
/// If `dst` is too small.
#[inline]
pub(crate) fn encode_slice(config: &Config, input: &[u8], dst: &mut [u8]) {
    let pairs = config.alphabet.pairs();
    let blocks = input.len() / 6;
    let (in_main, in_tail) = input.split_at(blocks * 6);
    let (out_main, out_tail) = dst.split_at_mut(blocks * 8);

    // The wide loop stays out of line: inlining it here pushes `Engine::encode`
    // past LLVM's inlining threshold, costing ~8% on short inputs.
    if blocks >= 8 {
        encode_main_wide(pairs, in_main, out_main);
    } else {
        for (chunk, out) in in_main
            .as_chunks::<6>()
            .0
            .iter()
            .zip(out_main.as_chunks_mut::<8>().0)
        {
            encode_block(pairs, chunk, out);
        }
    }

    // `in_tail` is 0..=5 bytes: at most one whole group, then 0..=2 bytes.
    let (groups, rest) = in_tail.as_chunks::<3>();
    let (out_groups, out_rest) = out_tail.split_at_mut(groups.len() * 4);
    for (g, out) in groups.iter().zip(out_groups.as_chunks_mut::<4>().0) {
        let n = (usize::from(g[0]) << 16) | (usize::from(g[1]) << 8) | usize::from(g[2]);
        *out = encode_group(pairs, n);
    }

    if let Some(&b0) = rest.first() {
        let b1 = rest.get(1).copied();
        let n = (usize::from(b0) << 16) | (usize::from(b1.unwrap_or(0)) << 8);
        let [c0, c1] = pairs[n >> 12].to_le_bytes();
        out_rest[0] = c0;
        out_rest[1] = c1;
        if b1.is_some() {
            // `index << 6` puts the index in a pair's first (low) slot.
            out_rest[2] = pairs[n & 0xFC0].to_le_bytes()[0];
        } else if config.padding {
            out_rest[2] = b'=';
        }
        if config.padding {
            out_rest[3] = b'=';
        }
    }
}

/// Two blocks per iteration, for inputs of at least 8 blocks. `in_main` is a
/// whole number of 6-byte blocks and `out_main` their 8-byte outputs.
#[inline(never)]
fn encode_main_wide(pairs: &[u16; 4096], in_main: &[u8], out_main: &mut [u8]) {
    let (in_wide, in_rest) = in_main.as_chunks::<12>();
    let (out_wide, out_rest) = out_main.split_at_mut(in_wide.len() * 16);

    for (chunk, out) in in_wide.iter().zip(out_wide.as_chunks_mut::<16>().0) {
        let load = |at: usize| {
            u32::from_be_bytes(chunk[at..].first_chunk::<4>().copied().unwrap_or_default())
        };
        let (a0, b0, a1, b1) = (load(0), load(2), load(6), load(8));

        out[0..4].copy_from_slice(&encode_group(pairs, (a0 >> 8) as usize));
        out[4..8].copy_from_slice(&encode_group(pairs, (b0 & 0x00FF_FFFF) as usize));
        out[8..12].copy_from_slice(&encode_group(pairs, (a1 >> 8) as usize));
        out[12..16].copy_from_slice(&encode_group(pairs, (b1 & 0x00FF_FFFF) as usize));
    }

    // At most one 6-byte block is left.
    if let (Some(chunk), Some(out)) = (in_rest.first_chunk::<6>(), out_rest.first_chunk_mut::<8>())
    {
        encode_block(pairs, chunk, out);
    }
}

/// Decodes `input` into `dst`, returning the number of bytes written.
///
/// Writes only the decoded bytes, so `dst` needs just the true decoded length.
///
/// # Errors
///
/// [`Error::InvalidCharacter`] or [`Error::InvalidLength`] if `input` is not
/// valid Base64 for `config`.
///
/// # Panics
///
/// If `dst` is too small.
#[inline]
pub(crate) fn decode_slice(config: &Config, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    decode_slice_impl(config, input, dst, false)
}

/// Like [`decode_slice`], but accepts padded and unpadded final groups alike.
#[inline]
pub(crate) fn decode_slice_forgiving(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<usize, Error> {
    decode_slice_impl(config, input, dst, true)
}

#[inline]
fn decode_slice_impl(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
    padding_indifferent: bool,
) -> Result<usize, Error> {
    // 8 characters -> 6 bytes per iteration. The last group, the only one that
    // may hold `=`, is always left to the tail.
    let len_safe = input.len().saturating_sub(4);
    let len_fast = len_safe - len_safe % 8;
    let out_fast = len_fast / 8 * 6;
    let shifted = config.alphabet.shifted();

    for (chars, out) in input[..len_fast]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst[..out_fast].as_chunks_mut::<6>().0)
    {
        let n1 = shifted[0][usize::from(chars[0])]
            | shifted[1][usize::from(chars[1])]
            | shifted[2][usize::from(chars[2])]
            | shifted[3][usize::from(chars[3])];
        let n2 = shifted[0][usize::from(chars[4])]
            | shifted[1][usize::from(chars[5])]
            | shifted[2][usize::from(chars[6])]
            | shifted[3][usize::from(chars[7])];

        if (n1 | n2) > GROUP_MAX {
            return Err(Error::InvalidCharacter);
        }

        let packed = ((u64::from(n1) << 40) | (u64::from(n2) << 16)).to_be_bytes();
        out.copy_from_slice(&packed[..6]);
    }

    let written = decode_tail(
        config,
        &input[len_fast..],
        &mut dst[out_fast..],
        padding_indifferent,
    )?;
    Ok(out_fast + written)
}

/// Decodes the last few groups, applying the padding and length rules.
#[inline]
fn decode_tail(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
    padding_indifferent: bool,
) -> Result<usize, Error> {
    let table = config.alphabet.decode_table();
    let len = input.len();
    let mut i = 0;
    let mut o = 0;

    while i < len {
        let remaining = len - i;
        let d0 = table[usize::from(input[i])];

        if remaining >= 4 {
            let b2 = input[i + 2];
            let b3 = input[i + 3];
            let d1 = table[usize::from(input[i + 1])];

            if b3 == b'=' {
                if (!config.padding && !padding_indifferent) || i + 4 != len {
                    return Err(Error::InvalidLength);
                }

                if b2 == b'=' {
                    // "XX==": the low 4 bits of d1 must be zero.
                    if (d0 | d1) & 0xC0 != 0 || d1 & 0x0F != 0 {
                        return Err(Error::InvalidCharacter);
                    }
                    dst[o] = (d0 << 2) | (d1 >> 4);
                    return Ok(o + 1);
                }

                // "XXX=": the low 2 bits of d2 must be zero.
                let d2 = table[usize::from(b2)];
                if (d0 | d1 | d2) & 0xC0 != 0 || d2 & 0x03 != 0 {
                    return Err(Error::InvalidCharacter);
                }
                dst[o] = (d0 << 2) | (d1 >> 4);
                dst[o + 1] = (d1 << 4) | (d2 >> 2);
                return Ok(o + 2);
            }

            let d2 = table[usize::from(b2)];
            let d3 = table[usize::from(b3)];
            if (d0 | d1 | d2 | d3) & 0xC0 != 0 {
                return Err(Error::InvalidCharacter);
            }
            dst[o] = (d0 << 2) | (d1 >> 4);
            dst[o + 1] = (d1 << 4) | (d2 >> 2);
            dst[o + 2] = (d2 << 6) | d3;

            i += 4;
            o += 3;
            continue;
        }

        // A partial final group: only legal without required padding, and a
        // single character can never encode a whole byte.
        if (config.padding && !padding_indifferent) || remaining == 1 {
            return Err(Error::InvalidLength);
        }

        let d1 = table[usize::from(input[i + 1])];
        if (d0 | d1) & 0xC0 != 0 {
            return Err(Error::InvalidCharacter);
        }

        if remaining == 2 {
            if d1 & 0x0F != 0 {
                return Err(Error::InvalidCharacter);
            }
            dst[o] = (d0 << 2) | (d1 >> 4);
            return Ok(o + 1);
        }

        let d2 = table[usize::from(input[i + 2])];
        if d2 & 0xC0 != 0 || d2 & 0x03 != 0 {
            return Err(Error::InvalidCharacter);
        }
        dst[o] = (d0 << 2) | (d1 >> 4);
        dst[o + 1] = (d1 << 4) | (d2 >> 2);
        return Ok(o + 2);
    }

    Ok(o)
}
