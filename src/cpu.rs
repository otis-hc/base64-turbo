//! Runtime CPU detection for the x86 kernels, resolved once and cached.

#[cfg(not(any(miri, kani)))]
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[cfg(b64_avx2)]
cpufeatures::new!(avx2_cpuid, "avx2");
#[cfg(b64_avx512)]
cpufeatures::new!(avx512_vbmi_cpuid, "avx512f", "avx512bw", "avx512vbmi");

// Ordered least- to most-capable, so callers compare with `>=`. `0` is scalar.
#[cfg(b64_avx2)]
pub(crate) const AVX2: u8 = 1;
#[cfg(b64_avx512)]
pub(crate) const AVX512_VBMI: u8 = 2;

const TIER_UNINIT: u8 = u8::MAX;

fn detect() -> u8 {
    #[cfg(b64_avx512)]
    if avx512_vbmi_cpuid::get() {
        return AVX512_VBMI;
    }
    #[cfg(b64_avx2)]
    if avx2_cpuid::get() {
        return AVX2;
    }
    0
}

/// The best compiled-in kernel tier this CPU supports.
///
/// One relaxed load after the first call; racing initializers store the same value.
#[inline]
pub(crate) fn tier() -> u8 {
    static CACHE: AtomicU8 = AtomicU8::new(TIER_UNINIT);

    match CACHE.load(Relaxed) {
        TIER_UNINIT => {
            let tier = detect();
            CACHE.store(tier, Relaxed);
            tier
        }
        tier => tier,
    }
}

/// Size of the largest data cache `CPUID` reports, or `None` if it reports none.
///
/// Intel leaf 4 and AMD leaf `0x8000_001D` share one layout, so a single walk
/// serves both.
// `__cpuid_count` is safe from Rust 1.94 but `unsafe` at the 1.93 MSRV; the
// `allow` keeps newer compilers from rejecting the blocks as unused.
#[cfg(not(any(miri, kani)))]
#[allow(unused_unsafe)]
fn detect_llc() -> Option<usize> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    // An unimplemented leaf returns another leaf's data, not zeros.
    let leaf = if unsafe { __cpuid_count(0x8000_0000, 0) }.eax >= 0x8000_001D {
        0x8000_001D
    } else if unsafe { __cpuid_count(0, 0) }.eax >= 4 {
        4
    } else {
        return None;
    };

    let mut best: u64 = 0;
    for sub in 0..16 {
        let r = unsafe { __cpuid_count(leaf, sub) };
        match r.eax & 0x1f {
            0 => break,    // no more caches
            2 => continue, // instruction cache
            _ => {}
        }
        let ways = u64::from((r.ebx >> 22) & 0x3ff) + 1;
        let partitions = u64::from((r.ebx >> 12) & 0x3ff) + 1;
        let line = u64::from(r.ebx & 0xfff) + 1;
        let sets = u64::from(r.ecx) + 1;
        best = best.max(ways * partitions * line * sets);
    }
    (best > 0).then(|| usize::try_from(best).unwrap_or(LLC_MAX))
}

#[cfg(not(any(miri, kani)))]
const LLC_UNINIT: usize = usize::MAX;
#[cfg(not(any(miri, kani)))]
const LLC_MAX: usize = usize::MAX - 1;

/// Last-level data cache size, detected once and cached.
#[cfg(not(any(miri, kani)))]
#[inline]
pub(crate) fn llc_bytes() -> Option<usize> {
    // `0` caches "CPUID reported none".
    static CACHE: AtomicUsize = AtomicUsize::new(LLC_UNINIT);

    let cached = match CACHE.load(Relaxed) {
        LLC_UNINIT => {
            let bytes = detect_llc().unwrap_or(0);
            CACHE.store(bytes, Relaxed);
            bytes
        }
        bytes => bytes,
    };
    (cached > 0).then_some(cached)
}
