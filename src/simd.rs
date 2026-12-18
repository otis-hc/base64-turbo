//! Vector kernels, the per-call choice among them, and the pieces they share.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`.

use crate::{Config, Error};

#[cfg(target_feature = "sse2")]
pub(crate) mod avx2;
#[cfg(target_feature = "sse2")]
pub(crate) mod avx512_vbmi;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;

#[cfg(target_feature = "sse2")]
pub(crate) use cpu_dispatch::tier::Avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use cpu_dispatch::tier::Neon;
/// AVX-512 F, BW and VBMI.
#[cfg(target_feature = "sse2")]
pub(crate) type Avx512Vbmi =
    cpu_dispatch::Cpu<{ cpu_dispatch::features!("avx512f", "avx512bw", "avx512vbmi") }>;

#[cfg(test)]
mod testutil;

// A kernel is entered only once it beats scalar, which is not the same as
// its vector width. Thresholds are measured through the public API:
// AVX2 on Coffee Lake, VBMI on Zen 5.

/// Encodes with the best vector kernel for this CPU and input length, or
/// returns `None`, writing nothing, where scalar is faster.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) -> Option<()> {
    let len = input.len();
    if len >= 16
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        avx512_vbmi::encode_slice_avx512_vbmi(vbmi, config, input, dst);
        return Some(());
    }
    // Below 48 bytes AVX2 runs one vector round plus most of the scalar
    // work, and loses to plain scalar.
    if len >= 48
        && config.alphabet.has_arithmetic_kernels()
        && let Some(avx2) = Avx2::get()
    {
        avx2::encode_slice_avx2(avx2, config, input, dst);
        return Some(());
    }
    None
}

/// As [`encode`], for decoding.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn decode(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    let len = input.len();
    // Measured interleaved with an allocation, as real callers run it;
    // a tight loop keeps the LUTs hot and puts the crossover lower.
    if len >= 28
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        return Some(avx512_vbmi::decode_slice_avx512_vbmi(
            vbmi, config, input, dst,
        ));
    }
    if len >= 36
        && config.alphabet.has_arithmetic_kernels()
        && let Some(avx2) = Avx2::get()
    {
        return Some(avx2::decode_slice_avx2(avx2, config, input, dst));
    }
    None
}

/// Encodes with the NEON kernel, or returns `None`, writing nothing, where
/// scalar is faster.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) -> Option<()> {
    if input.len() >= 16 {
        neon::encode_slice_neon(Neon::get()?, config, input, dst);
        return Some(());
    }
    None
}

/// As [`encode`], for decoding.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn decode(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    // One 16-character block plus the 5-character read-ahead margin.
    if input.len() >= 21 {
        return Some(neon::decode_slice_neon(Neon::get()?, config, input, dst));
    }
    None
}

/// `s[at..at + N]`, as an array; panics past the end, like indexing.
#[inline]
fn window<const N: usize>(s: &[u8], at: usize) -> &[u8; N] {
    let Some(w) = s[at..at + N].first_chunk() else {
        unreachable!()
    };
    w
}

/// As [`window`], mutably.
#[inline]
fn window_mut<const N: usize>(s: &mut [u8], at: usize) -> &mut [u8; N] {
    let Some(w) = s[at..at + N].first_chunk_mut() else {
        unreachable!()
    };
    w
}

/// Input length from which a kernel may use non-temporal stores:
/// `llc_eighths`/8 of the last-level cache, never below `floor`.
///
/// `floor` carries each kernel's own preconditions (proofs, tests), so scaling
/// may raise the gate but never lower it.
#[cfg(target_feature = "sse2")]
#[inline]
fn nontemporal_min(floor: usize, llc_eighths: usize) -> usize {
    let Some(llc) = cpu_dispatch::x86::llc_bytes() else {
        return floor;
    };
    (llc / 8).saturating_mul(llc_eighths).max(floor)
}
