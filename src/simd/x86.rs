//! Loads and stores between byte arrays and x86 vector registers: the only
//! memory accesses of the x86 kernels. Each moves exactly its array, so a
//! wrong size fails to compile; the masked ones move exactly their slice.

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

use arch::{
    __m128i, __m256i, __m512i, _mm_sfence, _mm_storeu_si128, _mm_stream_si128,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_storeu_si256,
    _mm512_loadu_si512, _mm512_mask_loadu_epi8, _mm512_mask_storeu_epi8, _mm512_maskz_loadu_epi8,
    _mm512_storeu_si512, _mm512_stream_si512,
};

#[cfg(any(kani, test))]
mod verify;

/// Defines loads (`load fn: array => vector`) and stores (`store fn: vector
/// => array`) through one unaligned load or store intrinsic.
macro_rules! moves {
    ($(
        $feature:literal $intrinsic:ident:
        $(load $load:ident: $from:ty => $vector:ty;)*
        $(store $store:ident: $v:ty => $to:ty;)*
    )+) => {$(
        $(
            #[inline]
            #[target_feature(enable = $feature)]
            pub(crate) fn $load(array: &$from) -> $vector {
                const { core::assert!(size_of::<$from>() == size_of::<$vector>()) };
                #[allow(unsafe_code, reason = "unaligned vector load")]
                // SAFETY: reads `size_of::<$vector>()` bytes, all of `array`.
                unsafe {
                    $intrinsic(core::ptr::from_ref(array).cast())
                }
            }
        )*
        $(
            #[inline]
            #[target_feature(enable = $feature)]
            pub(crate) fn $store(array: &mut $to, v: $v) {
                const { core::assert!(size_of::<$to>() == size_of::<$v>()) };
                #[allow(unsafe_code, reason = "unaligned vector store")]
                // SAFETY: writes `size_of::<$v>()` bytes, all of `array`.
                unsafe {
                    $intrinsic(core::ptr::from_mut(array).cast(), v);
                }
            }
        )*
    )+};
}

moves! {
    "sse2" _mm_storeu_si128:
        store store128: __m128i => [u8; 16];
    "avx" _mm256_loadu_si256:
        load load256: [u8; 32] => __m256i;
        load load_i8x32: [i8; 32] => __m256i;
        load load_i16x16: [i16; 16] => __m256i;
    "avx" _mm256_storeu_si256:
        store store256: __m256i => [u8; 32];
    "avx512f" _mm512_loadu_si512:
        load load512: [u8; 64] => __m512i;
        load load_i32x16: [i32; 16] => __m512i;
    "avx512f" _mm512_storeu_si512:
        store store512: __m512i => [u8; 64];
}

/// The mask of the first `n` byte lanes.
const fn lanes(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Loads `src` (at most its first 64 bytes), zeroing the lanes past it.
#[inline]
#[target_feature(enable = "avx512bw")]
pub(crate) fn load_masked(src: &[u8]) -> __m512i {
    #[allow(unsafe_code, reason = "masked vector load")]
    // SAFETY: reads only the lanes within `src`; masked-off lanes are never
    // accessed and cannot fault (Intel SDM Vol. 1, §15.4.1).
    unsafe {
        _mm512_maskz_loadu_epi8(lanes(src.len()), src.as_ptr().cast())
    }
}

/// As [`load_masked`], filling the lanes past `src` from `fill`.
#[inline]
#[target_feature(enable = "avx512bw")]
pub(crate) fn load_masked_or(fill: __m512i, src: &[u8]) -> __m512i {
    #[allow(unsafe_code, reason = "masked vector load")]
    // SAFETY: as in `load_masked`.
    unsafe {
        _mm512_mask_loadu_epi8(fill, lanes(src.len()), src.as_ptr().cast())
    }
}

/// Stores the first `dst.len()` (at most 64) lanes of `v` into `dst`.
#[inline]
#[target_feature(enable = "avx512bw")]
pub(crate) fn store_masked(dst: &mut [u8], v: __m512i) {
    #[allow(unsafe_code, reason = "masked vector store")]
    // SAFETY: writes only the lanes within `dst`; masked-off lanes are never
    // accessed and cannot fault.
    unsafe {
        _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast(), lanes(dst.len()), v);
    }
}

/// Fences pending non-temporal stores with `sfence` when dropped, unwinding
/// included. Streaming stores take one, so none can go unfenced.
pub(crate) struct NtFence(());

impl NtFence {
    /// Callable only with SSE enabled, so a fence proves `sfence` is usable.
    #[inline]
    #[target_feature(enable = "sse")]
    pub(crate) const fn new() -> Self {
        Self(())
    }
}

impl Drop for NtFence {
    #[inline]
    fn drop(&mut self) {
        #[allow(unsafe_code, reason = "`drop` cannot carry a target feature")]
        // SAFETY: `new`, the only constructor, needs SSE enabled.
        unsafe {
            _mm_sfence();
        }
    }
}

/// A non-temporal store where `dst` is 16-byte aligned, else a plain one.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn stream256(_: &NtFence, dst: &mut [u8; 32], v: __m256i) {
    if dst.as_ptr().addr().is_multiple_of(16) {
        let (lo, hi) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        let dst = dst.as_mut_ptr().cast::<__m128i>();
        #[allow(unsafe_code, reason = "non-temporal vector store")]
        // SAFETY: two 16-byte stores fill all 32 bytes of `dst`, whose
        // alignment was just checked.
        unsafe {
            _mm_stream_si128(dst, lo);
            _mm_stream_si128(dst.add(1), hi);
        }
        return;
    }
    store256(dst, v);
}

/// A non-temporal store where `dst` is 64-byte aligned, else a plain one.
#[inline]
#[target_feature(enable = "avx512f")]
pub(crate) fn stream512(_: &NtFence, dst: &mut [u8; 64], v: __m512i) {
    if dst.as_ptr().addr().is_multiple_of(64) {
        #[allow(unsafe_code, reason = "non-temporal vector store")]
        // SAFETY: writes all 64 bytes of `dst`, whose alignment was just checked.
        unsafe {
            _mm512_stream_si512(dst.as_mut_ptr().cast(), v);
        }
        return;
    }
    store512(dst, v);
}
