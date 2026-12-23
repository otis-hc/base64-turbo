//! Table-driven scalar kernels, in safe Rust.
//!
//! * encode: one 4096-entry table maps 12 input bits to their two characters.
//! * decode: four 256-entry tables hold each character's bits where they land in
//!   the output, so a group is four loads OR-ed together, and an invalid
//!   character (`u32::MAX`) pushes the OR past 24 bits.

#![forbid(unsafe_code)]
#![allow(clippy::trivially_copy_pass_by_ref)]

use crate::{Config, Error};

/// Largest value a valid 4-character group can OR to.
const GROUP_MAX: u32 = 0x00FF_FFFF;

/// Input lengths from which the unrolled loops pay for their call.
const ENC_WIDE_MIN: usize = 48;
const DEC_WIDE_MIN: usize = 65;

/// `s[at..at + N]`, as an array; panics past the end, like indexing.
#[inline]
pub(crate) fn window<const N: usize>(s: &[u8], at: usize) -> &[u8; N] {
    let Some(w) = s[at..at + N].first_chunk() else {
        unreachable!()
    };
    w
}

/// As [`window`], mutably.
#[inline]
pub(crate) fn window_mut<const N: usize>(s: &mut [u8], at: usize) -> &mut [u8; N] {
    let Some(w) = s[at..at + N].first_chunk_mut() else {
        unreachable!()
    };
    w
}

/// Encodes the 24-bit group in the high bits of `n`. Two 16-bit stores cost
/// less than merging the pairs into one 32-bit store.
#[inline]
fn encode_group(pairs: &[u16; 4096], n: u32, out: &mut [u8; 4]) {
    *window_mut(out, 0) = pairs[(n >> 20) as usize].to_le_bytes();
    *window_mut(out, 2) = pairs[(n >> 8 & 0xFFF) as usize].to_le_bytes();
}

/// Encodes all of `chunk`, at least two groups.
#[inline]
fn encode_block<const IN: usize, const OUT: usize>(
    pairs: &[u16; 4096],
    chunk: &[u8; IN],
    out: &mut [u8; OUT],
) {
    for (g, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let at = 3 * g;
        // Loads run a byte past their group; the last one starts a byte early.
        let n = if at + 4 <= IN {
            u32::from_be_bytes(*window(chunk, at))
        } else {
            u32::from_be_bytes(*window(chunk, at - 1)) << 8
        };
        encode_group(pairs, n, out);
    }
}

/// Encodes `input` into `dst`, which must be at least the encoded length.
///
/// # Panics
///
/// If `dst` is too small.
#[inline]
pub(crate) fn encode_slice(config: &Config, mut input: &[u8], mut dst: &mut [u8]) {
    let pairs = config.alphabet.pairs();
    if input.len() >= ENC_WIDE_MIN {
        let (wide, rest) = input.as_chunks::<24>();
        let (wide_out, rest_out) = dst.split_at_mut(32 * wide.len());
        encode_wide(pairs, wide, wide_out.as_chunks_mut().0);
        (input, dst) = (rest, rest_out);
    }
    let (blocks, mut rest) = input.as_chunks::<6>();
    let (blocks_out, mut rest_out) = dst.split_at_mut(8 * blocks.len());
    for (chunk, out) in blocks.iter().zip(blocks_out.as_chunks_mut::<8>().0) {
        encode_block(pairs, chunk, out);
    }
    if let Some((&[b0, b1, b2], tail)) = rest.split_first_chunk() {
        let (out, tail_out) = rest_out.split_at_mut(4);
        encode_group(
            pairs,
            u32::from_be_bytes([b0, b1, b2, 0]),
            window_mut(out, 0),
        );
        (rest, rest_out) = (tail, tail_out);
    }
    encode_partial(config, rest, rest_out);
}

/// Out of line: inlined, it slows short inputs down.
#[inline(never)]
fn encode_wide(pairs: &[u16; 4096], input: &[[u8; 24]], dst: &mut [[u8; 32]]) {
    for (chunk, out) in input.iter().zip(dst) {
        encode_block(pairs, chunk, out);
    }
}

/// Encodes the final 0..=2 bytes of an input, padded if `config` says so.
#[inline]
pub(crate) fn encode_partial(config: &Config, rest: &[u8], out_rest: &mut [u8]) {
    let pairs = config.alphabet.pairs();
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

/// Decodes `input` into `dst`, returning the number of bytes written.
///
/// Writes only the decoded bytes, so for valid `input` `dst` needs just the true
/// decoded length; otherwise [`decoded_len_estimate`](crate::Engine::decoded_len_estimate).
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
    let shifted = config.alphabet.shifted();
    let len = input.len();
    // Every group OR-ed together, checked once after the loops. Each store runs
    // a byte past its group, into the output of the characters left.
    let (mut i, mut o, mut seen) = (0, 0, 0);
    if len >= DEC_WIDE_MIN {
        let blocks = (len - 1) / 32;
        (i, o) = (32 * blocks, 24 * blocks);
        seen = decode_wide(shifted, &input[..i], &mut dst[..=o]);
    }
    // The last group, the only one that may hold `=`, is decoded on its own.
    while i + 8 < len {
        let chars: &[u8; 8] = window(input, i);
        let out: &mut [u8; 7] = window_mut(dst, o);
        let a = decode_group(shifted, window(chars, 0));
        let b = decode_group(shifted, window(chars, 4));
        seen |= a | b;
        *window_mut(out, 0) = a.to_le_bytes();
        *window_mut(out, 3) = b.to_le_bytes();
        (i, o) = (i + 8, o + 6);
    }
    if i + 4 < len {
        let n = decode_group(shifted, window(input, i));
        seen |= n;
        *window_mut(dst, o) = n.to_le_bytes();
        (i, o) = (i + 4, o + 3);
    }
    if seen > GROUP_MAX {
        return Err(body_error(shifted, &input[..i], len));
    }
    Ok(o + decode_last(config, &input[i..], &mut dst[o..], padding_indifferent)?)
}

/// Decodes blocks of 32 characters, returning their OR-ed groups. `dst` has a
/// byte more than the output, which the last store spills into.
///
/// Advancing `dst` instead of indexing it leaves the stores a plain
/// `base + offset`, which Intel's third address port can take (3% faster on Coffee Lake).
#[inline(never)]
fn decode_wide(shifted: &[[u32; 256]; 4], input: &[u8], mut dst: &mut [u8]) -> u32 {
    let mut seen = 0;
    for chars in input.as_chunks::<32>().0 {
        let out: &mut [u8; 25] = window_mut(dst, 0);
        for g in 0..8 {
            let n = decode_group(shifted, window(chars, 4 * g));
            seen |= n;
            *window_mut(out, 3 * g) = n.to_le_bytes();
        }
        dst = &mut dst[24..];
    }
    seen
}

/// The group's three bytes, first one lowest; above [`GROUP_MAX`] if invalid.
///
/// Two 16-bit loads: four byte loads saturate the load ports, and splitting one
/// 32-bit load takes more instructions.
#[inline]
fn decode_group(shifted: &[[u32; 256]; 4], chars: &[u8; 4]) -> u32 {
    let ab = u16::from_le_bytes(*window(chars, 0));
    let cd = u16::from_le_bytes(*window(chars, 2));
    shifted[0][usize::from(ab & 0xFF)]
        | shifted[1][usize::from(ab >> 8)]
        | shifted[2][usize::from(cd & 0xFF)]
        | shifted[3][usize::from(cd >> 8)]
}

/// The error for `body`, which holds an invalid group and is followed by the
/// last group of a `len`-character input.
///
/// Padding before the last group is a length error, but only near the end.
#[cold]
fn body_error(shifted: &[[u32; 256]; 4], body: &[u8], len: usize) -> Error {
    let near_end = (len - 4) / 8 * 8;
    let groups = body.as_chunks::<4>().0;
    let bad = groups
        .iter()
        .position(|chars| decode_group(shifted, chars) > GROUP_MAX);
    match bad {
        Some(g) if g * 4 >= near_end && groups[g][3] == b'=' => Error::InvalidLength,
        _ => Error::InvalidCharacter,
    }
}

/// Decodes the last 0..=4 characters, applying the padding and length rules.
#[inline]
fn decode_last(
    config: &Config,
    last: &[u8],
    dst: &mut [u8],
    padding_indifferent: bool,
) -> Result<usize, Error> {
    let shifted = config.alphabet.shifted();
    let at = |slot: usize, c: u8| shifted[slot][usize::from(c)];
    let (padded, c0, c1, c2) = match *last {
        [c0, c1, b'=', b'='] => (true, c0, c1, None),
        [c0, c1, c2, b'='] => (true, c0, c1, Some(c2)),
        [c0, c1, c2, c3] => {
            let n = at(0, c0) | at(1, c1) | at(2, c2) | at(3, c3);
            if n > GROUP_MAX {
                return Err(Error::InvalidCharacter);
            }
            let [b0, b1, b2, _] = n.to_le_bytes();
            *window_mut(dst, 0) = [b0, b1, b2];
            return Ok(3);
        }
        [c0, c1, c2] => (false, c0, c1, Some(c2)),
        [c0, c1] => (false, c0, c1, None),
        [] => return Ok(0),
        _ => return Err(Error::InvalidLength),
    };
    if padded != config.padding && !padding_indifferent {
        return Err(Error::InvalidLength);
    }
    // Bits past the decoded bytes: an invalid character or nonzero trailing bits.
    let n = at(0, c0) | at(1, c1) | c2.map_or(0, |c| at(2, c));
    let [b0, b1, ..] = n.to_le_bytes();
    if c2.is_some() {
        if n > 0xFFFF {
            return Err(Error::InvalidCharacter);
        }
        *window_mut(dst, 0) = [b0, b1];
        Ok(2)
    } else {
        if n > 0xFF {
            return Err(Error::InvalidCharacter);
        }
        dst[0] = b0;
        Ok(1)
    }
}
