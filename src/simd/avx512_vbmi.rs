//! AVX-512 VBMI kernels.
//!
//! Encode is three permutes per 48-byte vector: a `vpermb` gather, one
//! `vpmultishiftqb` that extracts all eight 6-bit fields, and a `vpermb`
//! through the alphabet. Decode is a `vpermi2b` reverse lookup with validity
//! folded into a `vpternlogd` OR tree.
//!
//! Remainders run as masked vector steps (a masked-off lane cannot fault), and
//! the final group is handled inline: entering the scalar kernel for it cost a
//! flat ~20 cycles per call on Zen 5. Both permute tables come from the
//! [`Alphabet`](crate::Alphabet), so custom alphabets run at full speed.
//!
//! Past the LLC both kernels are memory bound; see [`nontemporal_min`].

use crate::{Config, Error};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m512i, _mm512_loadu_si512, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_loadu_epi8,
    _mm512_mask_storeu_epi8, _mm512_maskz_loadu_epi8, _mm512_movepi8_mask, _mm512_or_si512,
    _mm512_set1_epi8, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_setzero_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi32,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m512i, _mm512_loadu_si512, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_loadu_epi8,
    _mm512_mask_storeu_epi8, _mm512_maskz_loadu_epi8, _mm512_movepi8_mask, _mm512_or_si512,
    _mm512_set1_epi8, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_setzero_si512, _mm512_storeu_si512, _mm512_ternarylogic_epi32,
};

// Miri cannot execute these; see the `zmm_*` shims below.
#[cfg(all(not(miri), target_arch = "x86"))]
use core::arch::x86::{
    _mm_sfence, _mm512_multishift_epi64_epi8, _mm512_permutex2var_epi8, _mm512_permutexvar_epi8,
    _mm512_stream_si512,
};
#[cfg(all(not(miri), target_arch = "x86_64"))]
use core::arch::x86_64::{
    _mm_sfence, _mm512_multishift_epi64_epi8, _mm512_permutex2var_epi8, _mm512_permutexvar_epi8,
    _mm512_stream_si512,
};

#[cfg(any(kani, test, miri))]
mod verify;

/// `vpermb` control gathering 48 input bytes into 8 qwords of
/// `[b2,b1,b0, b5,b4,b3, x,x]`, which makes every 6-bit field a contiguous bit
/// run for `vpmultishiftqb`.
#[allow(clippy::cast_possible_truncation)] // `q * 6 + 5` is at most 47
const fn build_encode_gather() -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut q = 0;
    while q < 8 {
        let b = (q * 6) as u8;
        let o = q * 8;
        t[o] = b + 2;
        t[o + 1] = b + 1;
        t[o + 2] = b;
        t[o + 3] = b + 5;
        t[o + 4] = b + 4;
        t[o + 5] = b + 3;
        t[o + 6] = b + 3;
        t[o + 7] = b + 3;
        q += 1;
    }
    t
}
const VBMI_ENCODE_GATHER: [u8; 64] = build_encode_gather();

/// `vpmultishiftqb` bit offsets: 18/12/6/0 for the low triple, 42/36/30/24 for
/// the high one.
const VBMI_MULTISHIFT: i64 = 0x181E_242A_0006_0C12_u64.cast_signed();

/// `vpmaddubsw` multiplier: each index pair -> `even * 64 + odd`.
const VBMI_PACK_L1: i16 = 0x0140;

/// `vpmaddwd` multiplier: each 12-bit pair -> one 24-bit group.
const VBMI_PACK_L2: i32 = 0x0001_1000;

/// `vpermb` control compressing 16 dwords (a big-endian triple in the low 3
/// bytes of each) into 48 contiguous bytes.
const VBMI_PACK_SHUFFLE: [i32; 16] = [
    0x0600_0102,
    0x090a_0405,
    0x0c0d_0e08,
    0x1610_1112,
    0x191a_1415,
    0x1c1d_1e18,
    0x2620_2122,
    0x292a_2425,
    0x2c2d_2e28,
    0x3630_3132,
    0x393a_3435,
    0x3c3d_3e38,
    0,
    0,
    0,
    0,
];

/// `vpermi2b` controls for the streaming decoder: `vmovntdq` only stores whole
/// vectors, so four packed vectors (192 bytes) become three 64-byte outputs,
/// each drawn from the pair it straddles. Slower than the `vpermb` packer when
/// cache-resident, so only the streaming loop uses it.
#[allow(clippy::cast_possible_truncation)] // every index is < 128 by construction
const fn build_stream_pack(which: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        // Output byte `g` is byte `2 - d % 3` of dword `d / 3` (`d = g % 48`)
        // in packed vector `g / 48`; +64 selects the second source.
        let g = which * 64 + i;
        let d = g % DEC_VEC_OUT;
        let src = 4 * (d / 3) + (2 - d % 3);
        t[i] = (src + if g / DEC_VEC_OUT == which { 0 } else { 64 }) as u8;
        i += 1;
    }
    t
}
const VBMI_STREAM_PACK: [[u8; 64]; 3] = [
    build_stream_pack(0),
    build_stream_pack(1),
    build_stream_pack(2),
];

// Strides. The Kani index proofs in `verify` import these rather than
// restating them.

const ENC_VEC: usize = 64;
const ENC_VEC_IN: usize = 48;
const ENC_VEC_OUT: usize = 64;
const ENC_UNROLL: usize = 4;
const ENC_QUAD_IN: usize = ENC_VEC_IN * ENC_UNROLL;
const ENC_QUAD_OUT: usize = ENC_VEC_OUT * ENC_UNROLL;
/// The last quad load ends at byte 208; 256 is the round number above it.
const ENC_QUAD_MIN: usize = 256;
/// A plain load reads 64 bytes to consume 48.
const ENC_SINGLE_MIN: usize = ENC_VEC;
const ENC_GROUP: usize = 3;

const DEC_VEC_IN: usize = 64;
const DEC_VEC_OUT: usize = 48;
const DEC_UNROLL: usize = 4;
const DEC_QUAD_IN: usize = DEC_VEC_IN * DEC_UNROLL;
const DEC_QUAD_OUT: usize = DEC_VEC_OUT * DEC_UNROLL;
const DEC_GROUP: usize = 4;
/// Every tier stops this short of the end, so the final group, the only one
/// that may hold `=`, is decided by the code that owns the padding rules.
const DEC_LEAD: usize = 4;
const DEC_QUAD_MIN: usize = DEC_QUAD_IN + DEC_LEAD;
const DEC_SINGLE_MIN: usize = DEC_VEC_IN + DEC_LEAD;
const DEC_MASKED_MIN: usize = DEC_GROUP + DEC_LEAD;

const LOW_48: u64 = (1u64 << DEC_VEC_OUT) - 1;

/// Floor of the streaming gate, and the bound the Kani stream-peel proofs
/// assume. It must leave a whole quad step after the worst-case alignment peel
/// (asserted below).
#[cfg(not(miri))]
const NONTEMPORAL_FLOOR: usize = 512 * 1024;
/// Lowered so Miri's small inputs reach the streaming tier and its peel.
#[cfg(miri)]
const NONTEMPORAL_FLOOR: usize = 1024;

/// Input length from which the top tier streams. Compared against input bytes
/// when encoding and characters when decoding; the measured crossover is at
/// the same input length for both.
///
/// Past the LLC each kernel sits on memory bandwidth (~24 GiB/s encode, ~32
/// decode on one Zen 5 core), and skipping read-for-ownership on the
/// destination is the only thing left that moves.
#[inline]
fn nontemporal_min() -> usize {
    super::nontemporal_min(NONTEMPORAL_FLOOR)
}

// Worst-case input the alignment peels consume: one masked encode step of at
// most 60 characters, and at most `3 * 64 - 3` decoded bytes.
const ENC_PEEL_MAX: usize = (ENC_VEC - 4) / 4 * ENC_GROUP;
const DEC_PEEL_MAX: usize = (3 * DEC_VEC_IN - 3) / 3 * DEC_GROUP;

const _: () = assert!(
    NONTEMPORAL_FLOOR >= ENC_QUAD_MIN + ENC_PEEL_MAX
        && NONTEMPORAL_FLOOR >= DEC_QUAD_MIN + DEC_PEEL_MAX,
    "NONTEMPORAL_FLOOR must leave a full quad step after the worst-case alignment peel"
);

// Miri cannot run the VBMI permutes or streaming stores, so these route to the
// Intel-pseudocode models and plain stores under Miri.

#[cfg(miri)]
use self::verify::intrinsic_models as m;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn zmm_permutexvar_epi8(idx: __m512i, a: __m512i) -> __m512i {
    #[cfg(miri)]
    {
        unsafe { m::permutexvar_epi8_model(idx, a) }
    }
    #[cfg(not(miri))]
    {
        _mm512_permutexvar_epi8(idx, a)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn zmm_permutex2var_epi8(a: __m512i, idx: __m512i, b: __m512i) -> __m512i {
    #[cfg(miri)]
    {
        unsafe { m::permutex2var_epi8_model(a, idx, b) }
    }
    #[cfg(not(miri))]
    {
        _mm512_permutex2var_epi8(a, idx, b)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn zmm_multishift_epi64_epi8(a: __m512i, b: __m512i) -> __m512i {
    #[cfg(miri)]
    {
        unsafe { m::multishift_epi64_epi8_model(a, b) }
    }
    #[cfg(not(miri))]
    {
        _mm512_multishift_epi64_epi8(a, b)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn zmm_stream(dst: *mut __m512i, val: __m512i) {
    #[cfg(miri)]
    unsafe {
        _mm512_storeu_si512(dst, val);
    }
    #[cfg(not(miri))]
    unsafe {
        _mm512_stream_si512(dst, val);
    }
}

#[inline]
fn sfence() {
    #[cfg(not(miri))]
    unsafe {
        _mm_sfence();
    }
}

/// Encodes the trailing 1-2 bytes inline. Returns `false` without writing if
/// `dst` lacks room.
///
/// # Safety
/// `src` must have `left` readable bytes, `left` must be 1 or 2, and `dst`
/// must be valid for `room` writable bytes.
#[inline]
unsafe fn encode_final_group(
    config: &Config,
    src: *const u8,
    dst: *mut u8,
    left: usize,
    room: usize,
) -> bool {
    let out = if config.padding { 4 } else { left + 1 };
    if out > room {
        return false;
    }
    let a = config.alphabet.as_bytes();
    let b0 = unsafe { *src };
    let b1 = if left == 2 { unsafe { *src.add(1) } } else { 0 };
    let n = (u32::from(b0) << 16) | (u32::from(b1) << 8);
    unsafe {
        *dst = a[(n >> 18) as usize & 0x3F];
        *dst.add(1) = a[(n >> 12) as usize & 0x3F];
        if left == 2 {
            *dst.add(2) = a[(n >> 6) as usize & 0x3F];
        }
        if config.padding {
            if left == 1 {
                *dst.add(2) = b'=';
            }
            *dst.add(3) = b'=';
        }
    }
    true
}

/// Decodes a trailing four-character group inline, returning the bytes
/// written (1-3).
///
/// Returns `None` for anything else (a misplaced `=`, padding on an unpadded
/// config, no room) so the scalar kernel applies its rules.
///
/// # Safety
/// `src` must have four readable characters, and `dst` must be valid for
/// `room` writable bytes.
#[inline]
unsafe fn decode_final_group(
    config: &Config,
    src: *const u8,
    dst: *mut u8,
    room: usize,
) -> Option<Result<usize, Error>> {
    let c0 = unsafe { *src };
    let c1 = unsafe { *src.add(1) };
    let c2 = unsafe { *src.add(2) };
    let c3 = unsafe { *src.add(3) };
    let pad = usize::from(c2 == b'=') + usize::from(c3 == b'=');
    let shape_ok = c0 != b'=' && c1 != b'=' && (c2 != b'=' || c3 == b'=');
    if !shape_ok || (pad > 0 && !config.padding) || 3 - pad > room {
        return None;
    }
    let t = config.alphabet.decode_table();
    let d0 = t[usize::from(c0)];
    let d1 = t[usize::from(c1)];
    let d2 = if c2 == b'=' { 0 } else { t[usize::from(c2)] };
    let d3 = if c3 == b'=' { 0 } else { t[usize::from(c3)] };
    if (d0 | d1 | d2 | d3) >= 0x80 {
        return Some(Err(Error::InvalidCharacter));
    }
    // Canonical padding: the dropped bits must be zero, as scalar requires.
    if (pad == 2 && d1 & 0x0F != 0) || (pad == 1 && d2 & 0x03 != 0) {
        return Some(Err(Error::InvalidCharacter));
    }
    let n = (u32::from(d0) << 18) | (u32::from(d1) << 12) | (u32::from(d2) << 6) | u32::from(d3);
    let b = n.to_be_bytes();
    unsafe {
        *dst = b[1];
        if pad < 2 {
            *dst.add(1) = b[2];
        }
        if pad == 0 {
            *dst.add(2) = b[3];
        }
    }
    Some(Ok(3 - pad))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(crate) unsafe fn encode_slice_avx512_vbmi(config: &Config, input: &[u8], dst_slice: &mut [u8]) {
    let mut src = input.as_ptr();
    let dst_start = dst_slice.as_mut_ptr();
    let mut dst = dst_start;
    let mut rem = input.len();

    let gather = unsafe { _mm512_loadu_si512(VBMI_ENCODE_GATHER.as_ptr().cast()) };
    let shifts = _mm512_set1_epi64(VBMI_MULTISHIFT);

    // `vpermb` ignores each index's top 2 bits, so they need no masking.
    let alphabet =
        unsafe { _mm512_loadu_si512(config.alphabet.as_bytes().as_ptr().cast::<__m512i>()) };

    // 48 input bytes -> 64 characters.
    macro_rules! encode_vec {
        ($v:expr) => {{
            let raw = $v;
            let g = unsafe { zmm_permutexvar_epi8(gather, raw) };
            let indices = unsafe { zmm_multishift_epi64_epi8(shifts, g) };
            unsafe { zmm_permutexvar_epi8(indices, alphabet) }
        }};
    }
    macro_rules! load_48 {
        ($off:expr) => {{ unsafe { _mm512_loadu_si512(src.add($off).cast()) } }};
    }

    // 192 input bytes -> 256 characters.
    macro_rules! encode_quad {
        ($store:ident) => {{
            let r0 = encode_vec!(load_48!(0));
            let r1 = encode_vec!(load_48!(ENC_VEC_IN));
            let r2 = encode_vec!(load_48!(2 * ENC_VEC_IN));
            let r3 = encode_vec!(load_48!(3 * ENC_VEC_IN));
            unsafe { $store(dst.cast(), r0) };
            unsafe { $store(dst.add(ENC_VEC_OUT).cast(), r1) };
            unsafe { $store(dst.add(2 * ENC_VEC_OUT).cast(), r2) };
            unsafe { $store(dst.add(3 * ENC_VEC_OUT).cast(), r3) };
            src = unsafe { src.add(ENC_QUAD_IN) };
            dst = unsafe { dst.add(ENC_QUAD_OUT) };
            rem -= ENC_QUAD_IN;
        }};
    }

    // `take`: whole groups, at most 48 bytes.
    macro_rules! encode_masked {
        ($take:expr) => {{
            let take = $take;
            let out = take / ENC_GROUP * 4;
            let v = unsafe { _mm512_maskz_loadu_epi8(u64::MAX >> (ENC_VEC - take), src.cast()) };
            let chars = encode_vec!(v);
            unsafe {
                _mm512_mask_storeu_epi8(dst.cast::<i8>(), u64::MAX >> (ENC_VEC - out), chars)
            };
            src = unsafe { src.add(take) };
            dst = unsafe { dst.add(out) };
            rem -= take;
        }};
    }

    if rem >= ENC_QUAD_MIN {
        // `vmovntdq` needs 64-byte alignment. One masked peel gets there, but
        // only from a 4-byte-aligned `dst`, since each group emits 4 characters.
        if rem >= nontemporal_min() && dst.addr().is_multiple_of(4) {
            let head = (ENC_VEC - (dst.addr() & (ENC_VEC - 1))) & (ENC_VEC - 1);
            if head > 0 {
                encode_masked!(head / 4 * ENC_GROUP);
            }
            debug_assert!(dst.addr().is_multiple_of(ENC_VEC));
            // Re-test alignment so a missed peel cannot fault.
            while dst.addr().is_multiple_of(ENC_VEC) && rem >= ENC_QUAD_MIN {
                encode_quad!(zmm_stream);
            }
            sfence();
        }

        while rem >= ENC_QUAD_MIN {
            encode_quad!(_mm512_storeu_si512);
        }
    }

    while rem >= ENC_SINGLE_MIN {
        let r = encode_vec!(load_48!(0));
        unsafe { _mm512_storeu_si512(dst.cast(), r) };
        src = unsafe { src.add(ENC_VEC_IN) };
        dst = unsafe { dst.add(ENC_VEC_OUT) };
        rem -= ENC_VEC_IN;
    }

    // At most twice: `rem < 64` here.
    while rem >= ENC_GROUP {
        encode_masked!((rem - rem % ENC_GROUP).min(ENC_VEC_IN));
    }

    let dst_off = unsafe { dst.offset_from(dst_start) }.cast_unsigned();
    debug_assert!(rem < ENC_GROUP);
    if rem == 0 {
        return;
    }
    if unsafe { encode_final_group(config, src, dst, rem, dst_slice.len() - dst_off) } {
        return;
    }
    unsafe { super::tail::encode(config, input, src, dst_slice, dst_off) };
}

#[derive(Clone, Copy)]
struct DecodeLuts {
    /// The 128-entry reverse table, split for `vpermi2b`.
    lut_lo: __m512i,
    lut_hi: __m512i,
    pack_l1: __m512i,
    pack_l2: __m512i,
    pack: __m512i,
    /// The alphabet's index-0 character: a valid filler for masked-off lanes.
    fill: __m512i,
}

/// Decodes `take` characters (whole groups, at most 64). Returns this step's
/// validity bits for the caller to fold in.
///
/// # Safety
/// `src` must have `take` characters and `dst` room for `take / 4 * 3` bytes.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn decode_masked_step(
    luts: &DecodeLuts,
    src: *const u8,
    dst: *mut u8,
    take: usize,
) -> __m512i {
    let out = take / DEC_GROUP * 3;
    let v =
        unsafe { _mm512_mask_loadu_epi8(luts.fill, u64::MAX >> (DEC_VEC_IN - take), src.cast()) };
    let idx = unsafe { zmm_permutex2var_epi8(luts.lut_lo, v, luts.lut_hi) };
    let m = _mm512_maddubs_epi16(idx, luts.pack_l1);
    let p = unsafe { zmm_permutexvar_epi8(luts.pack, _mm512_madd_epi16(m, luts.pack_l2)) };
    unsafe { _mm512_mask_storeu_epi8(dst.cast::<i8>(), u64::MAX >> (DEC_VEC_IN - out), p) };
    _mm512_ternarylogic_epi32::<0xFE>(_mm512_setzero_si512(), v, idx)
}

struct StreamState {
    src: *const u8,
    dst: *mut u8,
    rem: usize,
    bad: __m512i,
}

/// The decoder's streaming tier, using the [`VBMI_STREAM_PACK`] packer.
///
/// # Safety
/// `src`/`dst` must have `rem` characters and the corresponding output bytes
/// available, and `rem` must be at least [`NONTEMPORAL_FLOOR`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn decode_stream_loop(
    luts: &DecodeLuts,
    mut src: *const u8,
    mut dst: *mut u8,
    mut rem: usize,
) -> StreamState {
    let mut bad = _mm512_setzero_si512();

    // Peel to 64-byte alignment. 3 is coprime with 64, so whole groups reach
    // a boundary from any address within `head < 192` bytes.
    let mut head = (DEC_VEC_IN - (dst.addr() & (DEC_VEC_IN - 1))) & (DEC_VEC_IN - 1);
    while !head.is_multiple_of(3) {
        head += DEC_VEC_IN;
    }
    let mut chars = head / 3 * DEC_GROUP;
    while chars > 0 && rem >= DEC_QUAD_MIN {
        let take = chars.min(DEC_VEC_IN);
        bad = _mm512_or_si512(bad, unsafe { decode_masked_step(luts, src, dst, take) });
        src = unsafe { src.add(take) };
        dst = unsafe { dst.add(take / DEC_GROUP * 3) };
        rem -= take;
        chars -= take;
    }
    debug_assert!(dst.addr().is_multiple_of(DEC_VEC_IN));

    let pack0 = unsafe { _mm512_loadu_si512(VBMI_STREAM_PACK[0].as_ptr().cast()) };
    let pack1 = unsafe { _mm512_loadu_si512(VBMI_STREAM_PACK[1].as_ptr().cast()) };
    let pack2 = unsafe { _mm512_loadu_si512(VBMI_STREAM_PACK[2].as_ptr().cast()) };

    // Re-test alignment so a missed peel cannot fault.
    while dst.addr().is_multiple_of(DEC_VEC_IN) && rem >= DEC_QUAD_MIN {
        let v0 = unsafe { _mm512_loadu_si512(src.cast::<__m512i>()) };
        let v1 = unsafe { _mm512_loadu_si512(src.add(DEC_VEC_IN).cast::<__m512i>()) };
        let v2 = unsafe { _mm512_loadu_si512(src.add(2 * DEC_VEC_IN).cast::<__m512i>()) };
        let v3 = unsafe { _mm512_loadu_si512(src.add(3 * DEC_VEC_IN).cast::<__m512i>()) };

        let i0 = unsafe { zmm_permutex2var_epi8(luts.lut_lo, v0, luts.lut_hi) };
        let i1 = unsafe { zmm_permutex2var_epi8(luts.lut_lo, v1, luts.lut_hi) };
        let i2 = unsafe { zmm_permutex2var_epi8(luts.lut_lo, v2, luts.lut_hi) };
        let i3 = unsafe { zmm_permutex2var_epi8(luts.lut_lo, v3, luts.lut_hi) };

        let t0 = _mm512_ternarylogic_epi32::<0xFE>(v0, i0, v1);
        let t1 = _mm512_ternarylogic_epi32::<0xFE>(i1, v2, i2);
        let t2 = _mm512_ternarylogic_epi32::<0xFE>(v3, i3, t0);
        bad = _mm512_ternarylogic_epi32::<0xFE>(bad, t1, t2);

        let fold = |idx| _mm512_madd_epi16(_mm512_maddubs_epi16(idx, luts.pack_l1), luts.pack_l2);
        let f0 = fold(i0);
        let f1 = fold(i1);
        let f2 = fold(i2);
        let f3 = fold(i3);

        let o0 = unsafe { zmm_permutex2var_epi8(f0, pack0, f1) };
        let o1 = unsafe { zmm_permutex2var_epi8(f1, pack1, f2) };
        let o2 = unsafe { zmm_permutex2var_epi8(f2, pack2, f3) };
        unsafe { zmm_stream(dst.cast(), o0) };
        unsafe { zmm_stream(dst.add(DEC_VEC_IN).cast(), o1) };
        unsafe { zmm_stream(dst.add(2 * DEC_VEC_IN).cast(), o2) };

        src = unsafe { src.add(DEC_QUAD_IN) };
        dst = unsafe { dst.add(DEC_QUAD_OUT) };
        rem -= DEC_QUAD_IN;
    }
    sfence();

    StreamState { src, dst, rem, bad }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(crate) unsafe fn decode_slice_avx512_vbmi(
    config: &Config,
    input: &[u8],
    dst_slice: &mut [u8],
) -> Result<usize, Error> {
    let mut src = input.as_ptr();
    let dst_start = dst_slice.as_mut_ptr();
    let mut dst = dst_start;
    let mut rem = input.len();

    // `Alphabet::new` caps characters at 0x7E, so the low 128 entries hold
    // every valid one.
    let lut = config.alphabet.decode_table();
    let lut_lo = unsafe { _mm512_loadu_si512(lut.as_ptr().cast()) };
    let lut_hi = unsafe { _mm512_loadu_si512(lut.as_ptr().add(64).cast()) };

    let pack_l1 = _mm512_set1_epi16(VBMI_PACK_L1);
    let pack_l2 = _mm512_set1_epi32(VBMI_PACK_L2);
    let pack = unsafe { _mm512_loadu_si512(VBMI_PACK_SHUFFLE.as_ptr().cast()) };
    let luts = DecodeLuts {
        lut_lo,
        lut_hi,
        pack_l1,
        pack_l2,
        pack,
        fill: _mm512_set1_epi8(config.alphabet.as_bytes()[0].cast_signed()),
    };

    // A character is bad iff the input byte (>= 0x80, which `vpermi2b`
    // aliases) or its index (0xFF sentinel) has bit 7 set, so one OR of all
    // inputs and indices, tested once at the end, validates everything.
    let mut bad = _mm512_setzero_si512();

    macro_rules! fold_vec {
        ($idx:expr) => {{
            let m = _mm512_maddubs_epi16($idx, pack_l1);
            _mm512_madd_epi16(m, pack_l2)
        }};
    }
    macro_rules! pack_vec {
        ($idx:expr) => {{ unsafe { zmm_permutexvar_epi8(pack, fold_vec!($idx)) } }};
    }

    // Four loads, four lookups, and the validity fold.
    macro_rules! decode_quad_front {
        () => {{
            let v0 = unsafe { _mm512_loadu_si512(src.cast::<__m512i>()) };
            let v1 = unsafe { _mm512_loadu_si512(src.add(DEC_VEC_IN).cast::<__m512i>()) };
            let v2 = unsafe { _mm512_loadu_si512(src.add(2 * DEC_VEC_IN).cast::<__m512i>()) };
            let v3 = unsafe { _mm512_loadu_si512(src.add(3 * DEC_VEC_IN).cast::<__m512i>()) };

            let i0 = unsafe { zmm_permutex2var_epi8(lut_lo, v0, lut_hi) };
            let i1 = unsafe { zmm_permutex2var_epi8(lut_lo, v1, lut_hi) };
            let i2 = unsafe { zmm_permutex2var_epi8(lut_lo, v2, lut_hi) };
            let i3 = unsafe { zmm_permutex2var_epi8(lut_lo, v3, lut_hi) };

            // 0xFE is a 3-input OR.
            let t0 = _mm512_ternarylogic_epi32::<0xFE>(v0, i0, v1);
            let t1 = _mm512_ternarylogic_epi32::<0xFE>(i1, v2, i2);
            let t2 = _mm512_ternarylogic_epi32::<0xFE>(v3, i3, t0);
            bad = _mm512_ternarylogic_epi32::<0xFE>(bad, t1, t2);

            (i0, i1, i2, i3)
        }};
    }

    if rem >= DEC_QUAD_MIN {
        if rem >= nontemporal_min() {
            let stream = unsafe { decode_stream_loop(&luts, src, dst, rem) };
            src = stream.src;
            dst = stream.dst;
            rem = stream.rem;
            bad = _mm512_or_si512(bad, stream.bad);
        }

        while rem >= DEC_QUAD_MIN {
            let (i0, i1, i2, i3) = decode_quad_front!();

            let p0 = pack_vec!(i0);
            let p1 = pack_vec!(i1);
            let p2 = pack_vec!(i2);
            let p3 = pack_vec!(i3);

            // Each overhang of 16 is rewritten by the next store; only the
            // last needs a mask.
            unsafe { _mm512_storeu_si512(dst.cast(), p0) };
            unsafe { _mm512_storeu_si512(dst.add(DEC_VEC_OUT).cast(), p1) };
            unsafe { _mm512_storeu_si512(dst.add(2 * DEC_VEC_OUT).cast(), p2) };
            unsafe { _mm512_mask_storeu_epi8(dst.add(3 * DEC_VEC_OUT).cast::<i8>(), LOW_48, p3) };

            src = unsafe { src.add(DEC_QUAD_IN) };
            dst = unsafe { dst.add(DEC_QUAD_OUT) };
            rem -= DEC_QUAD_IN;
        }
    }

    while rem >= DEC_SINGLE_MIN {
        let v = unsafe { _mm512_loadu_si512(src.cast::<__m512i>()) };
        let idx = unsafe { zmm_permutex2var_epi8(lut_lo, v, lut_hi) };
        bad = _mm512_ternarylogic_epi32::<0xFE>(bad, v, idx);
        let p = pack_vec!(idx);
        unsafe { _mm512_mask_storeu_epi8(dst.cast::<i8>(), LOW_48, p) };
        src = unsafe { src.add(DEC_VEC_IN) };
        dst = unsafe { dst.add(DEC_VEC_OUT) };
        rem -= DEC_VEC_IN;
    }

    if rem >= DEC_MASKED_MIN {
        let take = (rem - DEC_LEAD) & !(DEC_GROUP - 1);
        bad = _mm512_or_si512(bad, unsafe { decode_masked_step(&luts, src, dst, take) });
        src = unsafe { src.add(take) };
        dst = unsafe { dst.add(take / DEC_GROUP * 3) };
    }

    if _mm512_movepi8_mask(bad) != 0 {
        return Err(Error::InvalidCharacter);
    }

    let dst_off = unsafe { dst.offset_from(dst_start) }.cast_unsigned();
    let done = unsafe { src.offset_from(input.as_ptr()) }.cast_unsigned();
    if input.len() - done == DEC_GROUP
        && let Some(r) = unsafe { decode_final_group(config, src, dst, dst_slice.len() - dst_off) }
    {
        return r.map(|written| dst_off + written);
    }
    unsafe { super::tail::decode(config, input, src, dst_slice, dst_off) }
}
