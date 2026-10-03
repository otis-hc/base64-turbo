//! Vector kernels and the pieces they share.

#[cfg(b64_avx2)]
mod avx2;
#[cfg(b64_avx512)]
mod avx512_vbmi;
#[cfg(b64_neon)]
mod neon;

#[cfg(b64_avx2)]
pub(crate) use avx2::{decode_slice_avx2, encode_slice_avx2};
#[cfg(b64_avx512)]
pub(crate) use avx512_vbmi::{decode_slice_avx512_vbmi, encode_slice_avx512_vbmi};
#[cfg(b64_neon)]
pub(crate) use neon::{decode_slice_neon, encode_slice_neon};

#[cfg(test)]
mod testutil;

// The Kani proofs' oracle. Also built for (non-Miri) tests, which pin it to the
// scalar kernel.
#[cfg(any(kani, all(test, not(miri))))]
mod refcodec;

// Streaming stores pay once the working set no longer fits in cache. Measured
// on Zen 5 (8 MiB L3): with a cache-resident destination they lose up to ~39%
// below ~0.6x LLC and win above it; a cold destination wins at every size.
// The gate sits where the resident case turns.
#[cfg(all(x86_simd, not(any(miri, kani))))]
const NONTEMPORAL_LLC_RATIO: usize = 5;
#[cfg(all(x86_simd, not(any(miri, kani))))]
const NONTEMPORAL_LLC_DIV: usize = 8;

/// Input length from which a kernel may use non-temporal stores: 5/8 of the
/// last-level cache, never below `floor`.
///
/// `floor` carries each kernel's own preconditions (proofs, tests), so scaling
/// may raise the gate but never lower it.
#[cfg(x86_simd)]
#[inline]
fn nontemporal_min(floor: usize) -> usize {
    // Neither Miri nor Kani executes `cpuid`; both are stated against the floor.
    #[cfg(any(miri, kani))]
    {
        floor
    }
    #[cfg(not(any(miri, kani)))]
    {
        let Some(llc) = crate::cpu::llc_bytes() else {
            return floor;
        };
        (llc / NONTEMPORAL_LLC_DIV)
            .saturating_mul(NONTEMPORAL_LLC_RATIO)
            .max(floor)
    }
}

/// Hands whatever the vector loops left to the scalar kernel. `src` is the
/// first unconsumed input byte; `dst_off` is how much has been written.
mod tail {
    use crate::{Config, Error, scalar};

    /// # Safety
    /// `src` must point within `input`.
    pub(super) unsafe fn encode(
        config: &Config,
        input: &[u8],
        src: *const u8,
        dst: &mut [u8],
        dst_off: usize,
    ) {
        let done = unsafe { src.offset_from(input.as_ptr()) }.cast_unsigned();
        if done < input.len() {
            scalar::encode_slice(config, &input[done..], &mut dst[dst_off..]);
        }
    }

    /// Returns the total bytes written.
    ///
    /// # Safety
    /// `src` must point within `input`.
    pub(super) unsafe fn decode(
        config: &Config,
        input: &[u8],
        src: *const u8,
        dst: &mut [u8],
        dst_off: usize,
    ) -> Result<usize, Error> {
        let done = unsafe { src.offset_from(input.as_ptr()) }.cast_unsigned();
        if done < input.len() {
            Ok(dst_off + scalar::decode_slice(config, &input[done..], &mut dst[dst_off..])?)
        } else {
            Ok(dst_off)
        }
    }
}

// AVX2 decode packing: fold four 6-bit indices into a 24-bit group, then
// gather the three bytes of each group.
#[cfg(b64_avx2)]
const PACK_L1: [i8; 32] = [
    0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01,
    0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01, 0x40, 0x01,
];

#[cfg(b64_avx2)]
const PACK_L2: [i16; 16] = [
    0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001, 0x1000, 0x0001,
    0x1000, 0x0001, 0x1000, 0x0001,
];

#[cfg(b64_avx2)]
const PACK_SHUFFLE: [i8; 32] = [
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12,
    -1, -1, -1, -1,
];
