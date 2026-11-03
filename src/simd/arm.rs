//! Loads and stores between arrays and `AArch64` Advanced SIMD registers: the
//! only memory accesses of the NEON kernels. Each moves exactly its array, so
//! a wrong size fails to compile.

use core::arch::aarch64::{
    int8x16_t, int16x8_t, uint8x16_t, uint16x8_t, vld1q_s8, vld1q_s16, vld1q_u8, vld1q_u16,
    vst1q_u8,
};

/// Defines loads by LD1, which needs no alignment.
macro_rules! loads {
    ($($load:ident: $array:ty => $vector:ty, $ld1:ident;)+) => {$(
        #[inline]
        #[target_feature(enable = "neon")]
        pub(crate) fn $load(array: &$array) -> $vector {
            const { core::assert!(size_of::<$array>() == size_of::<$vector>()) };
            #[allow(unsafe_code, reason = "Advanced SIMD load")]
            // SAFETY: reads `size_of::<$vector>()` bytes, all of `array`.
            unsafe {
                $ld1(array.as_ptr())
            }
        }
    )+};
}

loads! {
    load_u8: [u8; 16] => uint8x16_t, vld1q_u8;
    load_i8: [i8; 16] => int8x16_t, vld1q_s8;
    load_u16: [u16; 8] => uint16x8_t, vld1q_u16;
    load_i16: [i16; 8] => int16x8_t, vld1q_s16;
}

/// Stores by ST1, which needs no alignment.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn store_u8(array: &mut [u8; 16], v: uint8x16_t) {
    #[allow(unsafe_code, reason = "Advanced SIMD store")]
    // SAFETY: writes 16 bytes, all of `array`.
    unsafe {
        vst1q_u8(array.as_mut_ptr(), v);
    }
}

/// Every load and store reads or writes exactly its array and moves its bytes.
/// LD1/ST1 lower to plain unaligned accesses, which Kani runs without models.
#[cfg(kani)]
mod proofs {
    use super::*;
    use core::arch::aarch64::{vreinterpretq_u8_s8, vreinterpretq_u8_s16, vreinterpretq_u8_u16};

    #[kani::proof]
    fn moves() {
        let a: [u8; 16] = kani::any();
        let (i8s, u16s, i16s): ([i8; 16], [u16; 8], [i16; 8]) =
            (kani::any(), kani::any(), kani::any());

        let mut out = [0u8; 16];
        #[allow(unsafe_code, reason = "calls target-feature functions")]
        unsafe {
            store_u8(&mut out, load_u8(&a));
            assert_eq!(out, a);

            store_u8(&mut out, vreinterpretq_u8_s8(load_i8(&i8s)));
            assert!((0..16).all(|i| out[i] == i8s[i].to_ne_bytes()[0]));

            store_u8(&mut out, vreinterpretq_u8_u16(load_u16(&u16s)));
            assert!((0..16).all(|i| out[i] == u16s[i / 2].to_ne_bytes()[i % 2]));

            store_u8(&mut out, vreinterpretq_u8_s16(load_i16(&i16s)));
            assert!((0..16).all(|i| out[i] == i16s[i / 2].to_ne_bytes()[i % 2]));
        }
    }
}
