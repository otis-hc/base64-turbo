//! Vector kernels and the pieces they share.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`.

// Soft-float targets (`x86_64-unknown-none`, `*-uefi`, `aarch64-unknown-none-softfloat`)
// can't enable SSE or NEON in a kernel (rust-lang/rust#117938, #134375).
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
