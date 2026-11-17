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

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::x86::{load_masked_or512, load_masked512, store_masked512, stream512_with};
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m512i, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_movepi8_mask, _mm512_or_si512,
    _mm512_set1_epi8, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_setzero_si512, _mm512_ternarylogic_epi32,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m512i, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_movepi8_mask, _mm512_or_si512,
    _mm512_set1_epi8, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64,
    _mm512_setzero_si512, _mm512_ternarylogic_epi32,
};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    _mm512_multishift_epi64_epi8, _mm512_permutex2var_epi8, _mm512_permutexvar_epi8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _mm512_multishift_epi64_epi8, _mm512_permutex2var_epi8, _mm512_permutexvar_epi8,
};

#[cfg(test)]
mod tests;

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

// Strides.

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

/// Floor of the streaming gate. It must leave a whole quad step after the
/// worst-case alignment peel (asserted below).
const NONTEMPORAL_FLOOR: usize = 512 * 1024;

/// Input length from which the top tier streams. Compared against input bytes
/// when encoding and characters when decoding; the measured crossover is at
/// the same input length for both.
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

/// Encodes the trailing 1-2 bytes of `src` inline. Returns `false` without
/// writing if `dst` lacks room.
fn encode_final_group(config: &Config, src: &[u8], dst: &mut [u8]) -> bool {
    let left = src.len();
    debug_assert!(matches!(left, 1 | 2));
    let out = if config.padding { 4 } else { left + 1 };
    let Some(dst) = dst.get_mut(..out) else {
        return false;
    };
    let a = config.alphabet.as_bytes();
    let b1 = if left == 2 { src[1] } else { 0 };
    let n = (u32::from(src[0]) << 16) | (u32::from(b1) << 8);
    dst[0] = a[(n >> 18) as usize & 0x3F];
    dst[1] = a[(n >> 12) as usize & 0x3F];
    if left == 2 {
        dst[2] = a[(n >> 6) as usize & 0x3F];
    }
    if config.padding {
        if left == 1 {
            dst[2] = b'=';
        }
        dst[3] = b'=';
    }
    true
}

/// Decodes a trailing four-character group inline, returning the bytes
/// written (1-3).
///
/// Returns `None` for anything else (a misplaced `=`, padding on an unpadded
/// config, no room) so the scalar kernel applies its rules.
fn decode_final_group(
    config: &Config,
    [c0, c1, c2, c3]: [u8; 4],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    let pad = usize::from(c2 == b'=') + usize::from(c3 == b'=');
    let shape_ok = c0 != b'=' && c1 != b'=' && (c2 != b'=' || c3 == b'=');
    if !shape_ok || (pad > 0 && !config.padding) || 3 - pad > dst.len() {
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
    let written = 3 - pad;
    dst[..written].copy_from_slice(&n.to_be_bytes()[1..=written]);
    Some(Ok(written))
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Encodes `input` into `dst`, which must hold its encoded length.
    pub(crate) fn encode_slice_avx512_vbmi(config: &Config, input: &[u8], dst: &mut [u8]) {
        // The next step reads `input[i..]` and writes `dst[o..]`; `rem` is
        // what is left of `input`.
        let (mut i, mut o) = (0, 0);
        let mut rem = input.len();

        let gather = load(&VBMI_ENCODE_GATHER);
        let shifts = _mm512_set1_epi64(VBMI_MULTISHIFT);

        // `vpermb` ignores each index's top 2 bits, so they need no masking.
        let alphabet = load(config.alphabet.as_bytes());

        // 48 input bytes -> 64 characters.
        macro_rules! encode_vec {
            ($v:expr) => {{
                let g = _mm512_permutexvar_epi8(gather, $v);
                let indices = _mm512_multishift_epi64_epi8(shifts, g);
                _mm512_permutexvar_epi8(indices, alphabet)
            }};
        }
        macro_rules! load_48 {
            ($off:expr) => {
                load(window(input, i + $off))
            };
        }

        // 192 input bytes from `i` -> 256 characters.
        macro_rules! encode_quad {
            () => {
                [
                    encode_vec!(load_48!(0)),
                    encode_vec!(load_48!(ENC_VEC_IN)),
                    encode_vec!(load_48!(2 * ENC_VEC_IN)),
                    encode_vec!(load_48!(3 * ENC_VEC_IN)),
                ]
            };
        }

        // `take`: whole groups, at most 48 bytes.
        macro_rules! encode_masked {
            ($take:expr) => {{
                let take = $take;
                let out = take / ENC_GROUP * 4;
                let chars = encode_vec!(load_masked512(&input[i..i + take]));
                store_masked512(&mut dst[o..o + out], chars);
                i += take;
                o += out;
                rem -= take;
            }};
        }

        if rem >= ENC_QUAD_MIN {
            // `vmovntdq` needs 64-byte alignment. One masked peel gets there,
            // but only from a 4-byte-aligned `dst`, since each group emits 4
            // characters.
            let base = dst.as_ptr().addr();
            if rem >= nontemporal_min() && (base + o).is_multiple_of(4) {
                let head = (ENC_VEC - ((base + o) & (ENC_VEC - 1))) & (ENC_VEC - 1);
                if head > 0 {
                    encode_masked!(head / 4 * ENC_GROUP);
                }
                debug_assert!((base + o).is_multiple_of(ENC_VEC));
                let quads = quads(rem, ENC_QUAD_MIN, ENC_QUAD_IN);
                let out = dst[o..o + ENC_QUAD_OUT * quads].as_chunks_mut().0;
                stream512_with(out, |stream| {
                    for _ in 0..quads {
                        for r in encode_quad!() {
                            stream.push(r);
                        }
                        i += ENC_QUAD_IN;
                    }
                });
                o += ENC_QUAD_OUT * quads;
                rem -= ENC_QUAD_IN * quads;
            }

            while rem >= ENC_QUAD_MIN {
                let [r0, r1, r2, r3] = encode_quad!();
                store(window_mut(dst, o), r0);
                store(window_mut(dst, o + ENC_VEC_OUT), r1);
                store(window_mut(dst, o + 2 * ENC_VEC_OUT), r2);
                store(window_mut(dst, o + 3 * ENC_VEC_OUT), r3);
                i += ENC_QUAD_IN;
                o += ENC_QUAD_OUT;
                rem -= ENC_QUAD_IN;
            }
        }

        while rem >= ENC_SINGLE_MIN {
            let r = encode_vec!(load_48!(0));
            store(window_mut(dst, o), r);
            i += ENC_VEC_IN;
            o += ENC_VEC_OUT;
            rem -= ENC_VEC_IN;
        }

        // At most twice: `rem < 64` here.
        while rem >= ENC_GROUP {
            encode_masked!((rem - rem % ENC_GROUP).min(ENC_VEC_IN));
        }

        debug_assert!(rem < ENC_GROUP);
        if rem == 0 || encode_final_group(config, &input[i..], &mut dst[o..]) {
            return;
        }
        scalar::encode_slice(config, &input[i..], &mut dst[o..]);
    }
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

/// Decodes `src` (whole groups, at most 64 characters) into `dst`, which
/// holds exactly its output. Returns this step's validity bits for the caller
/// to fold in.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_masked_step(luts: &DecodeLuts, src: &[u8], dst: &mut [u8]) -> __m512i {
    let v = load_masked_or512(luts.fill, src);
    let idx = _mm512_permutex2var_epi8(luts.lut_lo, v, luts.lut_hi);
    let m = _mm512_maddubs_epi16(idx, luts.pack_l1);
    let p = _mm512_permutexvar_epi8(luts.pack, _mm512_madd_epi16(m, luts.pack_l2));
    store_masked512(dst, p);
    _mm512_ternarylogic_epi32::<0xFE>(_mm512_setzero_si512(), v, idx)
}

/// How many times a quad loop of `step` runs while at least `min` is left of
/// `rem`.
const fn quads(rem: usize, min: usize, step: usize) -> usize {
    if rem >= min {
        (rem - min) / step + 1
    } else {
        0
    }
}

struct StreamState {
    i: usize,
    o: usize,
    rem: usize,
    bad: __m512i,
}

/// The decoder's streaming tier, using the [`VBMI_STREAM_PACK`] packer,
/// from `input[i..]` and `dst[o..]` with `rem` characters left.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_stream_loop(
    luts: &DecodeLuts,
    input: &[u8],
    dst: &mut [u8],
    StreamState {
        mut i,
        mut o,
        mut rem,
        mut bad,
    }: StreamState,
) -> StreamState {
    // Peel to 64-byte alignment. 3 is coprime with 64, so whole groups reach
    // a boundary from any address within `head < 192` bytes.
    let base = dst.as_ptr().addr();
    let mut head = (DEC_VEC_IN - ((base + o) & (DEC_VEC_IN - 1))) & (DEC_VEC_IN - 1);
    while !head.is_multiple_of(3) {
        head += DEC_VEC_IN;
    }
    let mut chars = head / 3 * DEC_GROUP;
    while chars > 0 && rem >= DEC_QUAD_MIN {
        let take = chars.min(DEC_VEC_IN);
        let out = take / DEC_GROUP * 3;
        let step = decode_masked_step(luts, &input[i..i + take], &mut dst[o..o + out]);
        bad = _mm512_or_si512(bad, step);
        i += take;
        o += out;
        rem -= take;
        chars -= take;
    }
    debug_assert!((base + o).is_multiple_of(DEC_VEC_IN));

    let pack0 = load(&VBMI_STREAM_PACK[0]);
    let pack1 = load(&VBMI_STREAM_PACK[1]);
    let pack2 = load(&VBMI_STREAM_PACK[2]);

    // An unaligned `dst`, from a missed peel, stores plainly instead.
    let quads = quads(rem, DEC_QUAD_MIN, DEC_QUAD_IN);
    let out = dst[o..o + DEC_QUAD_OUT * quads].as_chunks_mut().0;
    stream512_with(out, |stream| {
        for _ in 0..quads {
            let v0 = load(window(input, i));
            let v1 = load(window(input, i + DEC_VEC_IN));
            let v2 = load(window(input, i + 2 * DEC_VEC_IN));
            let v3 = load(window(input, i + 3 * DEC_VEC_IN));

            let i0 = _mm512_permutex2var_epi8(luts.lut_lo, v0, luts.lut_hi);
            let i1 = _mm512_permutex2var_epi8(luts.lut_lo, v1, luts.lut_hi);
            let i2 = _mm512_permutex2var_epi8(luts.lut_lo, v2, luts.lut_hi);
            let i3 = _mm512_permutex2var_epi8(luts.lut_lo, v3, luts.lut_hi);

            let t0 = _mm512_ternarylogic_epi32::<0xFE>(v0, i0, v1);
            let t1 = _mm512_ternarylogic_epi32::<0xFE>(i1, v2, i2);
            let t2 = _mm512_ternarylogic_epi32::<0xFE>(v3, i3, t0);
            bad = _mm512_ternarylogic_epi32::<0xFE>(bad, t1, t2);

            let fold =
                |idx| _mm512_madd_epi16(_mm512_maddubs_epi16(idx, luts.pack_l1), luts.pack_l2);
            let f0 = fold(i0);
            let f1 = fold(i1);
            let f2 = fold(i2);
            let f3 = fold(i3);

            stream.push(_mm512_permutex2var_epi8(f0, pack0, f1));
            stream.push(_mm512_permutex2var_epi8(f1, pack1, f2));
            stream.push(_mm512_permutex2var_epi8(f2, pack2, f3));
            i += DEC_QUAD_IN;
        }
    });
    o += DEC_QUAD_OUT * quads;
    rem -= DEC_QUAD_IN * quads;

    StreamState { i, o, rem, bad }
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Decodes `input` into `dst`, which must hold its decoded length.
    pub(crate) fn decode_slice_avx512_vbmi(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        // As in the encoder.
        let (mut i, mut o) = (0, 0);
        let mut rem = input.len();

        // `Alphabet::new` caps characters at 0x7E, so the low 128 entries hold
        // every valid one.
        let lut = config.alphabet.decode_table();
        let lut_lo = load(window(lut, 0));
        let lut_hi = load(window(lut, 64));

        let pack_l1 = _mm512_set1_epi16(VBMI_PACK_L1);
        let pack_l2 = _mm512_set1_epi32(VBMI_PACK_L2);
        let pack = cast(VBMI_PACK_SHUFFLE);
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
            ($idx:expr) => {
                _mm512_permutexvar_epi8(pack, fold_vec!($idx))
            };
        }

        // Four loads, four lookups, and the validity fold.
        macro_rules! decode_quad_front {
            () => {{
                let v0 = load(window(input, i));
                let v1 = load(window(input, i + DEC_VEC_IN));
                let v2 = load(window(input, i + 2 * DEC_VEC_IN));
                let v3 = load(window(input, i + 3 * DEC_VEC_IN));

                let i0 = _mm512_permutex2var_epi8(lut_lo, v0, lut_hi);
                let i1 = _mm512_permutex2var_epi8(lut_lo, v1, lut_hi);
                let i2 = _mm512_permutex2var_epi8(lut_lo, v2, lut_hi);
                let i3 = _mm512_permutex2var_epi8(lut_lo, v3, lut_hi);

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
                let state = StreamState { i, o, rem, bad };
                StreamState { i, o, rem, bad } = decode_stream_loop(&luts, input, dst, state);
            }

            while rem >= DEC_QUAD_MIN {
                let (i0, i1, i2, i3) = decode_quad_front!();

                let p0 = pack_vec!(i0);
                let p1 = pack_vec!(i1);
                let p2 = pack_vec!(i2);
                let p3 = pack_vec!(i3);

                // Each overhang of 16 is rewritten by the next store; only the
                // last needs a mask.
                store(window_mut(dst, o), p0);
                store(window_mut(dst, o + DEC_VEC_OUT), p1);
                store(window_mut(dst, o + 2 * DEC_VEC_OUT), p2);
                store_masked512(&mut dst[o + 3 * DEC_VEC_OUT..o + DEC_QUAD_OUT], p3);

                i += DEC_QUAD_IN;
                o += DEC_QUAD_OUT;
                rem -= DEC_QUAD_IN;
            }
        }

        while rem >= DEC_SINGLE_MIN {
            let v = load(window(input, i));
            let idx = _mm512_permutex2var_epi8(lut_lo, v, lut_hi);
            bad = _mm512_ternarylogic_epi32::<0xFE>(bad, v, idx);
            store_masked512(&mut dst[o..o + DEC_VEC_OUT], pack_vec!(idx));
            i += DEC_VEC_IN;
            o += DEC_VEC_OUT;
            rem -= DEC_VEC_IN;
        }

        if rem >= DEC_MASKED_MIN {
            let take = (rem - DEC_LEAD) & !(DEC_GROUP - 1);
            let out = take / DEC_GROUP * 3;
            let step = decode_masked_step(&luts, &input[i..i + take], &mut dst[o..o + out]);
            bad = _mm512_or_si512(bad, step);
            i += take;
            o += out;
        }

        if _mm512_movepi8_mask(bad) != 0 {
            return Err(Error::InvalidCharacter);
        }

        if input.len() - i == DEC_GROUP
            && let Some(r) = decode_final_group(config, *window(input, i), &mut dst[o..])
        {
            return r.map(|written| o + written);
        }
        Ok(o + scalar::decode_slice(config, &input[i..], &mut dst[o..])?)
    }
}
