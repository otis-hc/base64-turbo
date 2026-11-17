//! Vector kernels and the pieces they share.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod avx512_vbmi;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use cpu_dispatch::tier::Avx2;
#[cfg(target_arch = "aarch64")]
pub(crate) use cpu_dispatch::tier::Neon;
/// AVX-512 F, BW and VBMI.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) type Avx512Vbmi =
    cpu_dispatch::Cpu<{ cpu_dispatch::features!("avx512f", "avx512bw", "avx512vbmi") }>;

#[cfg(test)]
mod testutil;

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

// Streaming stores pay once the working set no longer fits in cache. Measured
// on Zen 5 (8 MiB L3): with a cache-resident destination they lose up to ~39%
// below ~0.6x LLC and win above it; a cold destination wins at every size.
// The gate sits where the resident case turns.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const NONTEMPORAL_LLC_RATIO: usize = 5;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const NONTEMPORAL_LLC_DIV: usize = 8;

/// Input length from which a kernel may use non-temporal stores: 5/8 of the
/// last-level cache, never below `floor`.
///
/// `floor` carries each kernel's own preconditions (proofs, tests), so scaling
/// may raise the gate but never lower it.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn nontemporal_min(floor: usize) -> usize {
    let Some(llc) = cpu_dispatch::x86::llc_bytes() else {
        return floor;
    };
    (llc / NONTEMPORAL_LLC_DIV)
        .saturating_mul(NONTEMPORAL_LLC_RATIO)
        .max(floor)
}
