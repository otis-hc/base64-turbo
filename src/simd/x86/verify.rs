//! Kani proofs for every memory access in [`super`]: each reads or writes
//! exactly its array or slice, and moves the bytes it claims.
//!
//! Kani cannot run the masked instructions, so their proofs swap in models
//! transcribed line by line from the Intel Intrinsics Guide; the models are
//! checked against the real instructions by `models_match_hardware`.

// The models access memory through raw pointers, as the pseudocode does.
#![allow(unsafe_code)]

use super::arch::{__m128i, __m512i};

#[cfg_attr(kani, allow(dead_code, reason = "reached only through `kani::stub`"))]
mod models {
    use super::{__m128i, __m512i};
    use core::mem::transmute;

    // STUB: _mm512_mask_loadu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_mask_loadu_epi8
    pub(super) unsafe fn mask_loadu_epi8_model(
        src: __m512i,
        k: u64,
        mem_addr: *const i8,
    ) -> __m512i {
        let src: [u8; 64] = unsafe { transmute(src) };
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		dst[i+7:i] := MEM[mem_addr+i+7:mem_addr+i]
                dst[i / 8] = unsafe { mem_addr.add(i / 8).read_unaligned() }.cast_unsigned();
            // 	ELSE
            } else {
                // 		dst[i+7:i] := src[i+7:i]
                dst[i / 8] = src[i / 8];
            }
            // 	FI
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_maskz_loadu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_maskz_loadu_epi8
    //
    // NOTE: as `mask_loadu_epi8_model`, the masked-off lanes are never read.
    pub(super) unsafe fn maskz_loadu_epi8_model(k: u64, mem_addr: *const i8) -> __m512i {
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		dst[i+7:i] := MEM[mem_addr+i+7:mem_addr+i]
                dst[i / 8] = unsafe { mem_addr.add(i / 8).read_unaligned() }.cast_unsigned();
            // 	ELSE
            } else {
                // 		dst[i+7:i] := 0
                dst[i / 8] = 0;
            }
            // 	FI
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_mask_storeu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_mask_storeu_epi8
    //
    // NOTE: as `mask_loadu_epi8_model`, the masked-off lanes are never written.
    pub(super) unsafe fn mask_storeu_epi8_model(mem_addr: *mut i8, k: u64, a: __m512i) {
        let a: [u8; 64] = unsafe { transmute(a) };

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		MEM[mem_addr+i+7:mem_addr+i] := a[i+7:i]
                unsafe { mem_addr.add(i / 8).write_unaligned(a[i / 8].cast_signed()) };
            }
            // 	FI
        }
        // ENDFOR
    }

    // STUB: _mm_stream_si128
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_stream_si128
    pub(super) unsafe fn stream_si128_model(mem_addr: *mut __m128i, a: __m128i) {
        // NOTE: from the description, which the pseudocode omits: "mem_addr must
        // be aligned on a 16-byte boundary or a general-protection exception may
        // be generated."
        assert!(
            mem_addr.addr().is_multiple_of(16),
            "movntdq: unaligned mem_addr"
        );

        // MEM[mem_addr+127:mem_addr] := a[127:0]
        unsafe { mem_addr.write_unaligned(a) };
    }

    // STUB: _mm512_stream_si512
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_stream_si512
    pub(super) unsafe fn stream_si512_model(mem_addr: *mut __m512i, a: __m512i) {
        // NOTE: from the description, which the pseudocode omits: "mem_addr must
        // be aligned on a 64-byte boundary or a general-protection exception may
        // be generated."
        assert!(
            mem_addr.addr().is_multiple_of(64),
            "vmovntdq: unaligned mem_addr"
        );

        // MEM[mem_addr+511:mem_addr] := a[511:0]
        unsafe { mem_addr.write_unaligned(a) };
    }

    // STUB: _mm_sfence
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sfence
    //
    // NOTE: the guide gives no pseudocode; the fence orders stores and changes
    // no memory, which a single-threaded proof cannot observe.
    #[cfg(kani)]
    pub(super) fn sfence_model() {}
}

#[cfg(kani)]
mod proofs {
    use super::super::*;
    #[allow(unused_imports, reason = "used only in `kani::stub` paths")]
    use super::models as m;

    /// Big enough for a slice past one vector. Each masked proof places its
    /// slice at the end of the buffer, so any access past the slice leaves the
    /// allocation and fails the proof.
    const BUF: usize = 72;

    /// `buf[BUF - len..]` for an arbitrary `len`.
    fn any_tail(buf: &[u8; BUF]) -> &[u8] {
        let len: usize = kani::any();
        kani::assume(len <= BUF);
        &buf[BUF - len..]
    }

    fn bytes<const N: usize>(v: &[u8]) -> [u8; N] {
        let mut out = [0; N];
        out.copy_from_slice(&v[..N]);
        out
    }

    #[kani::proof]
    fn fixed_width_moves() {
        let a: [u8; 64] = kani::any();
        let a32: [u8; 32] = bytes(&a);
        let (i8s, i16s, i32s): ([i8; 32], [i16; 16], [i32; 16]) =
            (kani::any(), kani::any(), kani::any());

        let mut out128 = [0u8; 16];
        let mut out256 = [0u8; 32];
        let mut out512 = [0u8; 64];
        unsafe {
            store512(&mut out512, load512(&a));
            assert_eq!(out512, a);

            store256(&mut out256, load256(&a32));
            assert_eq!(out256, a32);

            store128(&mut out128, _mm256_castsi256_si128(load256(&a32)));
            assert_eq!(out128, bytes::<16>(&a32));

            store256(&mut out256, load_i8x32(&i8s));
            assert!((0..32).all(|i| out256[i] == i8s[i].to_ne_bytes()[0]));

            store256(&mut out256, load_i16x16(&i16s));
            assert!((0..32).all(|i| out256[i] == i16s[i / 2].to_ne_bytes()[i % 2]));

            store512(&mut out512, load_i32x16(&i32s));
            assert!((0..64).all(|i| out512[i] == i32s[i / 4].to_ne_bytes()[i % 4]));
        }
    }

    #[kani::proof]
    #[kani::stub(_mm512_maskz_loadu_epi8, m::maskz_loadu_epi8_model)]
    fn load_masked_reads_only_its_slice() {
        let buf: [u8; BUF] = kani::any();
        let src = any_tail(&buf);

        let mut got = [0u8; 64];
        unsafe { store512(&mut got, load_masked(src)) };
        assert!((0..64).all(|i| got[i] == src.get(i).copied().unwrap_or(0)));
    }

    #[kani::proof]
    #[kani::stub(_mm512_mask_loadu_epi8, m::mask_loadu_epi8_model)]
    fn load_masked_or_reads_only_its_slice() {
        let buf: [u8; BUF] = kani::any();
        let fill: [u8; 64] = kani::any();
        let src = any_tail(&buf);

        let mut got = [0u8; 64];
        unsafe { store512(&mut got, load_masked_or(load512(&fill), src)) };
        assert!((0..64).all(|i| got[i] == src.get(i).copied().unwrap_or(fill[i])));
    }

    #[kani::proof]
    #[kani::stub(_mm512_mask_storeu_epi8, m::mask_storeu_epi8_model)]
    fn store_masked_writes_only_its_slice() {
        let v: [u8; 64] = kani::any();
        let before: [u8; BUF] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= BUF);
        let at = BUF - len;

        let mut buf = before;
        unsafe { store_masked(&mut buf[at..], load512(&v)) };
        assert!((0..BUF).all(|i| buf[i]
            == if (at..at + 64).contains(&i) {
                v[i - at]
            } else {
                before[i]
            }));
    }

    /// `N` bytes at an arbitrary offset into a 64-byte-aligned buffer, so the
    /// streaming and fallback branches are both reached.
    #[repr(align(64))]
    struct Aligned([u8; 128]);

    fn any_window<const N: usize>(buf: &mut Aligned) -> &mut [u8; N] {
        let at: usize = kani::any();
        kani::assume(at <= 128 - N);
        crate::simd::window_mut(&mut buf.0, at)
    }

    #[kani::proof]
    #[kani::stub(_mm_stream_si128, m::stream_si128_model)]
    #[kani::stub(_mm_sfence, m::sfence_model)]
    fn stream256_writes_only_its_array() {
        let v: [u8; 32] = kani::any();
        let mut buf = Aligned([0; 128]);
        let dst = any_window::<32>(&mut buf);
        kani::cover!(dst.as_ptr().addr().is_multiple_of(16), "streams");
        unsafe {
            let fence = NtFence::new();
            stream256(&fence, dst, load256(&v));
        }
        assert_eq!(*dst, v);
    }

    #[kani::proof]
    #[kani::stub(_mm512_stream_si512, m::stream_si512_model)]
    #[kani::stub(_mm_sfence, m::sfence_model)]
    fn stream512_writes_only_its_array() {
        let v: [u8; 64] = kani::any();
        let mut buf = Aligned([0; 128]);
        let dst = any_window::<64>(&mut buf);
        kani::cover!(dst.as_ptr().addr().is_multiple_of(64), "streams");
        unsafe {
            let fence = NtFence::new();
            stream512(&fence, dst, load512(&v));
        }
        assert_eq!(*dst, v);
    }
}

#[cfg(test)]
mod tests {
    use super::super::arch::{
        _mm_sfence, _mm_stream_si128, _mm512_mask_loadu_epi8, _mm512_mask_storeu_epi8,
        _mm512_maskz_loadu_epi8, _mm512_stream_si512,
    };
    use super::super::lanes;
    use super::models as m;
    use super::{__m128i, __m512i};
    use crate::cpu::Avx512Vbmi;
    use core::mem::transmute;
    use rand::RngExt;

    #[repr(align(64))]
    struct Aligned([u8; 64]);

    fn zmm(b: [u8; 64]) -> __m512i {
        unsafe { transmute::<[u8; 64], __m512i>(b) }
    }

    fn bytes(v: __m512i) -> [u8; 64] {
        unsafe { transmute::<__m512i, [u8; 64]>(v) }
    }

    /// Every prefix mask `lanes` produces, then random ones.
    #[target_feature(enable = "avx512f,avx512bw")]
    fn compare_avx512() {
        let mut rng = rand::rng();
        let random: Vec<u64> = (0..256).map(|_| rng.random()).collect();
        for k in (0..=64).map(lanes).chain(random) {
            let (src, fill, value): ([u8; 64], [u8; 64], [u8; 64]) =
                (rng.random(), rng.random(), rng.random());
            let (fill, value, p) = (zmm(fill), zmm(value), src.as_ptr().cast());
            unsafe {
                assert_eq!(
                    bytes(_mm512_mask_loadu_epi8(fill, k, p)),
                    bytes(m::mask_loadu_epi8_model(fill, k, p)),
                    "mask_loadu, k={k:#018x}"
                );
                assert_eq!(
                    bytes(_mm512_maskz_loadu_epi8(k, p)),
                    bytes(m::maskz_loadu_epi8_model(k, p)),
                    "maskz_loadu, k={k:#018x}"
                );

                let (mut real, mut model) = (src, src);
                _mm512_mask_storeu_epi8(real.as_mut_ptr().cast(), k, value);
                m::mask_storeu_epi8_model(model.as_mut_ptr().cast(), k, value);
                assert_eq!(real, model, "mask_storeu, k={k:#018x}");
            }
        }

        let value = zmm(rng.random());
        let (mut real, mut model) = (Aligned([0; 64]), Aligned([0; 64]));
        unsafe {
            _mm512_stream_si512(real.0.as_mut_ptr().cast(), value);
            _mm_sfence();
            m::stream_si512_model(model.0.as_mut_ptr().cast(), value);
        }
        assert_eq!(real.0, model.0, "stream_si512");
    }

    #[test]
    fn models_match_hardware() {
        let value: [u8; 16] = rand::rng().random();
        let value = unsafe { transmute::<[u8; 16], __m128i>(value) };
        let (mut real, mut model) = (Aligned([0; 64]), Aligned([0; 64]));
        unsafe {
            _mm_stream_si128(real.0.as_mut_ptr().cast(), value);
            _mm_sfence();
            m::stream_si128_model(model.0.as_mut_ptr().cast(), value);
        }
        assert_eq!(real.0, model.0, "stream_si128");

        if Avx512Vbmi::get().is_none() {
            eprintln!("skipping the AVX-512 models: host CPU lacks AVX-512 BW");
            return;
        }
        // SAFETY: VBMI implies F and BW, all just detected.
        unsafe { compare_avx512() };
    }
}
