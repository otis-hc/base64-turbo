//! AVX-512 VBMI kernels.
//!
//! Encode is three permutes per 48-byte vector: a `vpermb` gather, one
//! `vpmultishiftqb` that extracts all eight 6-bit fields, and a `vpermb`
//! through the alphabet. Decode is a `vpermi2b` reverse lookup with validity
//! folded into a `vpternlogd` OR tree.
//!
//! The final partial group stays in the vector path too: encode blends in the
//! `=` padding, and decode stops at it and checks the dropped bits by mask, so
//! a short input is one masked step and no call ever enters the scalar kernel
//! for valid input. Both permute tables come from the
//! [`Alphabet`](crate::Alphabet), so custom alphabets run at full speed.
//!
//! Past the LLC both kernels are memory bound; see [`nontemporal_min`].

use super::{window, window_mut};
use crate::{Alphabet, Config, Error, scalar};
use cpu_dispatch::x86::{
    load_masked_or512, load_masked512, prefetch_t0, store_masked512, stream512_with,
};
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m512i, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_blend_epi8,
    _mm512_mask_test_epi8_mask, _mm512_movepi8_mask, _mm512_or_si512, _mm512_set1_epi8,
    _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512,
    _mm512_ternarylogic_epi32,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m512i, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_blend_epi8,
    _mm512_mask_test_epi8_mask, _mm512_movepi8_mask, _mm512_or_si512, _mm512_set1_epi8,
    _mm512_set1_epi16, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512,
    _mm512_ternarylogic_epi32,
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

/// `vpermi2b` controls packing a decoded quad: four folded vectors (192
/// bytes) become three whole 64-byte outputs, each drawn from the pair it
/// straddles. One shuffle fewer than a `vpermb` per vector, and no overhang.
#[allow(clippy::cast_possible_truncation)] // every index is < 128 by construction
const fn build_quad_pack(which: usize) -> [u8; 64] {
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
const VBMI_QUAD_PACK: [[u8; 64]; 3] = [build_quad_pack(0), build_quad_pack(1), build_quad_pack(2)];

// Strides.

const ENC_VEC: usize = 64;
const ENC_VEC_IN: usize = 48;
const ENC_VEC_OUT: usize = 64;
const ENC_UNROLL: usize = 4;
const ENC_QUAD_IN: usize = ENC_VEC_IN * ENC_UNROLL;
const ENC_QUAD_OUT: usize = ENC_VEC_OUT * ENC_UNROLL;
/// The last of a quad's loads ends 16 bytes past the 192 it consumes.
const ENC_QUAD_LOAD: usize = ENC_QUAD_IN + ENC_VEC - ENC_VEC_IN;
const ENC_GROUP: usize = 3;
/// As `DEC_PREFETCH`, in input bytes: 6-16% faster on Zen 5.
const ENC_PREFETCH: core::ops::Range<usize> = 3 << 18..3 << 20;
/// Input length from which the encoder aligns `dst`: below it, the peel costs
/// more than the split stores it saves.
const ENC_ALIGN_MIN: usize = 1024;

const DEC_VEC_IN: usize = 64;
const DEC_VEC_OUT: usize = 48;
const DEC_UNROLL: usize = 4;
const DEC_QUAD_IN: usize = DEC_VEC_IN * DEC_UNROLL;
const DEC_QUAD_OUT: usize = DEC_VEC_OUT * DEC_UNROLL;
const DEC_GROUP: usize = 4;
/// Input length from which the decoder aligns `dst`.
const DEC_ALIGN_MIN: usize = 4096;
/// Input lengths, in characters, at which the quad loop hints its input
/// [`PREFETCH_QUADS`] quads ahead.
/// Past the L2 the hardware prefetchers alone leave it waiting: Zen 5 decodes
/// 4-10% faster from 1 MiB of characters to 4 MiB. Below that the hint costs
/// ~5%; past ~5 MiB it loses, up to ~30% by 14 MiB.
const DEC_PREFETCH: core::ops::Range<usize> = 1 << 20..4 << 20;
/// How many quads ahead both kernels hint their input.
const PREFETCH_QUADS: usize = 4;
/// Input lengths, in characters, whose quads decode in a plain loop. Below,
/// `dst` is unaligned and a load can wait behind a split store; above, loads
/// fed from the L2 must issue a quad early. Zen 5 decodes 4 KiB 7% faster.
const DEC_PLAIN_LOOP: core::ops::Range<usize> = DEC_ALIGN_MIN..16 << 10;

/// Floor of the streaming gate. It must leave a whole quad step after the
/// worst-case alignment peel (asserted below).
const NONTEMPORAL_FLOOR: usize = 512 * 1024;

/// Zen 5 (8 MiB L3 reported): with a cache-resident destination, streaming
/// loses up to ~30% at 10 MiB and wins from ~24 MiB on, for both directions.
const NONTEMPORAL_LLC_EIGHTHS: usize = 24;

/// Input length from which the top tier streams. Compared against input bytes
/// when encoding and characters when decoding; the measured crossover is at
/// the same input length for both.
#[inline]
fn nontemporal_min() -> usize {
    super::nontemporal_min(NONTEMPORAL_FLOOR, NONTEMPORAL_LLC_EIGHTHS)
}

// Worst-case input the alignment peels consume: one masked encode step of at
// most 60 characters, and at most `3 * 64 - 3` decoded bytes.
const ENC_PEEL_MAX: usize = (ENC_VEC - 4) / 4 * ENC_GROUP;
const DEC_PEEL_MAX: usize = (3 * DEC_VEC_IN - 3) / 3 * DEC_GROUP;

const _: () = assert!(
    NONTEMPORAL_FLOOR >= ENC_QUAD_LOAD + ENC_PEEL_MAX
        && NONTEMPORAL_FLOOR >= DEC_QUAD_IN + DEC_PEEL_MAX,
    "NONTEMPORAL_FLOOR must leave a full quad step after the worst-case alignment peel"
);

/// The mask of lanes `lo..hi`.
const fn lanes(lo: usize, hi: usize) -> u64 {
    const fn below(n: usize) -> u64 {
        if n >= 64 { u64::MAX } else { (1 << n) - 1 }
    }
    below(hi) & !below(lo)
}

/// How many leading characters of `input` the vector path decodes: all but
/// the `=` padding. `None` for a shape that is never valid, which the scalar
/// kernel then rejects with its own error.
fn vector_end(config: &Config, input: &[u8]) -> Option<usize> {
    let len = input.len();
    if config.padding {
        let pad = match input {
            [.., b'=', b'='] => 2,
            [.., b'='] => 1,
            _ => 0,
        };
        len.is_multiple_of(DEC_GROUP).then_some(len - pad)
    } else if len % DEC_GROUP == 1 || input.last() == Some(&b'=') {
        None
    } else {
        Some(len)
    }
}

struct EncodeLuts {
    gather: __m512i,
    shifts: __m512i,
    alphabet: __m512i,
}

impl EncodeLuts {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn new(alphabet: &Alphabet) -> Self {
        Self {
            gather: load(&VBMI_ENCODE_GATHER),
            shifts: _mm512_set1_epi64(VBMI_MULTISHIFT),
            // `vpermb` ignores each index's top 2 bits, so they need no masking.
            alphabet: load(alphabet.as_bytes()),
        }
    }

    /// The low 48 bytes of `v` -> 64 characters.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn encode(&self, v: __m512i) -> __m512i {
        let g = _mm512_permutexvar_epi8(self.gather, v);
        _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(self.shifts, g), self.alphabet)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn quad(&self, src: &[u8; ENC_QUAD_LOAD]) -> [__m512i; 4] {
        [
            self.encode(load(window(src, 0))),
            self.encode(load(window(src, ENC_VEC_IN))),
            self.encode(load(window(src, 2 * ENC_VEC_IN))),
            self.encode(load(window(src, 3 * ENC_VEC_IN))),
        ]
    }
}

/// Encodes more than 48 bytes through every tier. Out of line, so that short
/// inputs skip its register-heavy frame.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn encode_bulk(config: &Config, input: &[u8], dst: &mut [u8]) {
    let luts = EncodeLuts::new(config.alphabet);

    // The next step reads `input[i..]` and writes `dst[o..]`.
    let (mut i, mut o) = (0, 0);

    if input.len() >= ENC_ALIGN_MIN {
        // A 64-byte store that splits a cache line costs two. Whole groups
        // reach a line boundary, but only from a 4-byte-aligned `dst`. The
        // peel stores a whole vector; the next step rewrites its overhang.
        let base = dst.as_ptr().addr();
        if base.is_multiple_of(4) {
            store(window_mut(dst, 0), luts.encode(load(window(input, 0))));
            o = base.wrapping_neg() % ENC_VEC;
            i = o / 4 * ENC_GROUP;
        }

        if input.len() - i >= nontemporal_min() {
            let quads = (input.len() - i - (ENC_QUAD_LOAD - ENC_QUAD_IN)) / ENC_QUAD_IN;
            let out = dst[o..o + ENC_QUAD_OUT * quads].as_chunks_mut().0;
            // An unaligned `dst`, from a skipped peel, stores plainly.
            stream512_with(out, |stream| {
                for _ in 0..quads {
                    for r in luts.quad(window(input, i)) {
                        stream.push(r);
                    }
                    i += ENC_QUAD_IN;
                }
            });
            o += ENC_QUAD_OUT * quads;
        }
    }

    let prefetch = ENC_PREFETCH.contains(&(input.len() - i));
    while input.len() - i >= ENC_QUAD_LOAD {
        let ahead = i + PREFETCH_QUADS * ENC_QUAD_IN;
        if prefetch && let Some(ahead) = input.get(ahead..ahead + ENC_QUAD_IN) {
            for line in 0..ENC_QUAD_IN / ENC_VEC {
                prefetch_t0(&ahead[line * ENC_VEC]);
            }
        }
        let out: &mut [u8; ENC_QUAD_OUT] = window_mut(dst, o);
        let [r0, r1, r2, r3] = luts.quad(window(input, i));
        store(window_mut(out, 0), r0);
        store(window_mut(out, ENC_VEC_OUT), r1);
        store(window_mut(out, 2 * ENC_VEC_OUT), r2);
        store(window_mut(out, 3 * ENC_VEC_OUT), r3);
        i += ENC_QUAD_IN;
        o += ENC_QUAD_OUT;
    }

    while input.len() - i >= ENC_VEC {
        store(window_mut(dst, o), luts.encode(load(window(input, i))));
        i += ENC_VEC_IN;
        o += ENC_VEC_OUT;
    }

    // 49..=63 bytes left: their encoding outlasts a whole vector.
    if input.len() - i > ENC_VEC_IN {
        let r = luts.encode(load_masked512(&input[i..i + ENC_VEC_IN]));
        store(window_mut(dst, o), r);
        i += ENC_VEC_IN;
        o += ENC_VEC_OUT;
    }

    encode_tail(&luts, config, &input[i..], &mut dst[o..]);
}

/// Encodes the last 0..=48 bytes, a partial group included: its zero-filled
/// bytes encode as the leading characters, then `=` fills the rest.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn encode_tail(luts: &EncodeLuts, config: &Config, input: &[u8], dst: &mut [u8]) {
    let left = input.len();
    let chars = (left * 4).div_ceil(3);
    let out = if config.padding {
        left.div_ceil(3) * 4
    } else {
        chars
    };
    let r = luts.encode(load_masked512(input));
    let r = _mm512_mask_blend_epi8(lanes(chars, out), r, _mm512_set1_epi8(b'='.cast_signed()));
    store_masked512(&mut dst[..out], r);
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Encodes `input` into `dst`, which must hold exactly its encoded length.
    #[inline]
    pub(crate) fn encode_slice_avx512_vbmi(config: &Config, input: &[u8], dst: &mut [u8]) {
        if input.len() > ENC_VEC_IN {
            encode_bulk(config, input, dst);
        } else {
            encode_tail(&EncodeLuts::new(config.alphabet), config, input, dst);
        }
    }
}

struct DecodeLuts {
    /// The 128-entry reverse table, split for `vpermi2b`.
    lut_lo: __m512i,
    lut_hi: __m512i,
    pack_l1: __m512i,
    pack_l2: __m512i,
    pack: __m512i,
    quad_pack: [__m512i; 3],
    /// The alphabet's index-0 character: a valid filler for masked-off lanes.
    fill: __m512i,
}

impl DecodeLuts {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn new(alphabet: &Alphabet) -> Self {
        // `Alphabet::new` caps characters at 0x7E, so the low 128 entries hold
        // every valid one.
        let lut = alphabet.decode_table();
        Self {
            lut_lo: load(window(lut, 0)),
            lut_hi: load(window(lut, 64)),
            pack_l1: _mm512_set1_epi16(VBMI_PACK_L1),
            pack_l2: _mm512_set1_epi32(VBMI_PACK_L2),
            pack: cast(VBMI_PACK_SHUFFLE),
            quad_pack: VBMI_QUAD_PACK.map(|p| load(&p)),
            fill: _mm512_set1_epi8(alphabet.as_bytes()[0].cast_signed()),
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn lookup(&self, v: __m512i) -> __m512i {
        _mm512_permutex2var_epi8(self.lut_lo, v, self.lut_hi)
    }

    /// Indices -> one big-endian triple in the low 3 bytes of each dword.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn fold(&self, idx: __m512i) -> __m512i {
        _mm512_madd_epi16(_mm512_maddubs_epi16(idx, self.pack_l1), self.pack_l2)
    }

    /// Indices -> 48 bytes in the low lanes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn pack(&self, idx: __m512i) -> __m512i {
        _mm512_permutexvar_epi8(self.pack, self.fold(idx))
    }

    /// Decodes a [`load_quad`] into three 64-byte vectors, folding its
    /// validity bits into `bad`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn quad(&self, [v0, v1, v2, v3]: [__m512i; 4], bad: &mut __m512i) -> [__m512i; 3] {
        // 0xFE is a 3-input OR. The inputs are folded first so that the
        // lookups may overwrite them, saving a table copy each.
        let t0 = _mm512_ternarylogic_epi32::<0xFE>(v0, v1, v2);
        let t1 = _mm512_ternarylogic_epi32::<0xFE>(*bad, v3, t0);

        let i0 = self.lookup(v0);
        let i1 = self.lookup(v1);
        let i2 = self.lookup(v2);
        let i3 = self.lookup(v3);

        let t2 = _mm512_ternarylogic_epi32::<0xFE>(t1, i0, i1);
        *bad = _mm512_ternarylogic_epi32::<0xFE>(t2, i2, i3);

        let f0 = self.fold(i0);
        let f1 = self.fold(i1);
        let f2 = self.fold(i2);
        let f3 = self.fold(i3);

        let [p0, p1, p2] = self.quad_pack;
        [
            _mm512_permutex2var_epi8(f0, p0, f1),
            _mm512_permutex2var_epi8(f1, p1, f2),
            _mm512_permutex2var_epi8(f2, p2, f3),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn store_quad(out: &mut [u8; DEC_QUAD_OUT], [p0, p1, p2]: [__m512i; 3]) {
    store(window_mut(out, 0), p0);
    store(window_mut(out, DEC_VEC_IN), p1);
    store(window_mut(out, 2 * DEC_VEC_IN), p2);
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn load_quad(src: &[u8; DEC_QUAD_IN]) -> [__m512i; 4] {
    [
        load(window(src, 0)),
        load(window(src, DEC_VEC_IN)),
        load(window(src, 2 * DEC_VEC_IN)),
        load(window(src, 3 * DEC_VEC_IN)),
    ]
}

/// Decodes `src` (whole groups, at most 64 characters) into `dst`, which
/// holds exactly its output. Returns this step's validity bits for the caller
/// to fold in.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_masked_step(luts: &DecodeLuts, src: &[u8], dst: &mut [u8]) -> __m512i {
    let v = load_masked_or512(luts.fill, src);
    let idx = luts.lookup(v);
    store_masked512(dst, luts.pack(idx));
    _mm512_ternarylogic_epi32::<0xFE>(_mm512_setzero_si512(), v, idx)
}

/// Decoder progress: the next step reads `input[i..]` and writes `dst[o..]`.
struct DecodeState {
    i: usize,
    o: usize,
    /// A character is bad iff the input byte (>= 0x80, which `vpermi2b`
    /// aliases) or its index (0xFF sentinel) has bit 7 set, so one OR of all
    /// inputs and indices, tested once at the end, validates everything.
    bad: __m512i,
}

impl DecodeState {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn start() -> Self {
        Self {
            i: 0,
            o: 0,
            bad: _mm512_setzero_si512(),
        }
    }
}

/// Decodes whole groups until `dst[o..]` is 64-byte aligned, in independent
/// vector steps whose overhang the following stores rewrite.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_align_peel(
    luts: &DecodeLuts,
    input: &[u8],
    dst: &mut [u8],
    DecodeState { i, o, mut bad }: DecodeState,
) -> DecodeState {
    // The distance to the boundary, plus the multiple of 64 that makes it
    // whole groups: 129 is 1 mod 64 and 0 mod 3.
    let gap = (dst.as_ptr().addr() + o).wrapping_neg() % DEC_VEC_IN;
    let head = gap * 129 % (3 * DEC_VEC_IN);
    for k in 0..head.div_ceil(DEC_VEC_OUT) {
        let v = load(window(input, i + k * DEC_VEC_IN));
        let idx = luts.lookup(v);
        bad = _mm512_ternarylogic_epi32::<0xFE>(bad, v, idx);
        store(window_mut(dst, o + k * DEC_VEC_OUT), luts.pack(idx));
    }
    DecodeState {
        i: i + head / 3 * DEC_GROUP,
        o: o + head,
        bad,
    }
}

/// The decoder's streaming tier, from `input[i..end]` into an aligned
/// `dst[o..]`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_stream_loop(
    luts: &DecodeLuts,
    input: &[u8],
    end: usize,
    dst: &mut [u8],
    DecodeState {
        mut i,
        mut o,
        mut bad,
    }: DecodeState,
) -> DecodeState {
    // An unaligned `dst`, from a missed peel, stores plainly instead.
    let quads = (end - i) / DEC_QUAD_IN;
    let out = dst[o..o + DEC_QUAD_OUT * quads].as_chunks_mut().0;
    stream512_with(out, |stream| {
        for src in input[i..end].as_chunks().0 {
            for v in luts.quad(load_quad(src), &mut bad) {
                stream.push(v);
            }
        }
    });
    i += DEC_QUAD_IN * quads;
    o += DEC_QUAD_OUT * quads;

    DecodeState { i, o, bad }
}

/// Decodes `input[..end]`, more than 64 characters, through every tier. Out of
/// line, so that short inputs skip its register-heavy frame.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_bulk(
    alphabet: &Alphabet,
    input: &[u8],
    end: usize,
    dst: &mut [u8],
) -> Result<usize, Error> {
    let luts = DecodeLuts::new(alphabet);
    let mut state = DecodeState::start();
    if end >= DEC_ALIGN_MIN {
        state = decode_align_peel(&luts, input, dst, state);
    }
    if end >= nontemporal_min() {
        state = decode_stream_loop(&luts, input, end, dst, state);
    }
    let DecodeState {
        mut i,
        mut o,
        mut bad,
    } = state;

    let src = input[i..end].as_chunks::<DEC_QUAD_IN>().0;
    let out = dst[o..].as_chunks_mut::<DEC_QUAD_OUT>().0;
    let quads = src.len().min(out.len());
    let prefetch = DEC_PREFETCH.contains(&(end - i));
    if DEC_PLAIN_LOOP.contains(&end) {
        for (src, out) in src.iter().zip(&mut out[..quads]) {
            store_quad(out, luts.quad(load_quad(src), &mut bad));
        }
    } else if let Some(first) = src.first() {
        // Each step loads the next quad before storing its own (the last
        // reloads itself).
        let mut next = load_quad(first);
        for (k, out) in out[..quads].iter_mut().enumerate() {
            let cur = next;
            next = load_quad(&src[(k + 1).min(quads - 1)]);
            if prefetch {
                let ahead = &src[(k + PREFETCH_QUADS).min(quads - 1)];
                for line in 0..DEC_UNROLL {
                    prefetch_t0(&ahead[line * DEC_VEC_IN]);
                }
            }
            store_quad(out, luts.quad(cur, &mut bad));
        }
    }
    i += DEC_QUAD_IN * quads;
    o += DEC_QUAD_OUT * quads;

    while end - i >= DEC_VEC_IN && dst.len() - o >= DEC_VEC_IN {
        let v = load(window(input, i));
        let idx = luts.lookup(v);
        bad = _mm512_ternarylogic_epi32::<0xFE>(bad, v, idx);
        store(window_mut(dst, o), luts.pack(idx));
        i += DEC_VEC_IN;
        o += DEC_VEC_OUT;
    }

    // Fewer than 86 characters left, whose output has no room to overhang.
    if end - i > DEC_VEC_IN {
        let step = decode_masked_step(
            &luts,
            &input[i..i + DEC_VEC_IN],
            &mut dst[o..o + DEC_VEC_OUT],
        );
        bad = _mm512_or_si512(bad, step);
        i += DEC_VEC_IN;
        o += DEC_VEC_OUT;
    }

    decode_tail(&luts, input, end, dst, DecodeState { i, o, bad })
}

/// Decodes the last 0..=64 characters, `input[i..end]`, and checks everything.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_tail(
    luts: &DecodeLuts,
    input: &[u8],
    end: usize,
    dst: &mut [u8],
    DecodeState { i, o, mut bad }: DecodeState,
) -> Result<usize, Error> {
    // A partial group's missing characters decode as index 0, so the bytes
    // past its output hold exactly the bits the scalar kernel requires to be
    // zero.
    let left = end - i;
    let out = left * 3 / 4;
    let v = load_masked_or512(luts.fill, &input[i..end]);
    let idx = luts.lookup(v);
    let p = luts.pack(idx);
    store_masked512(&mut dst[o..o + out], p);
    bad = _mm512_ternarylogic_epi32::<0xFE>(bad, v, idx);
    let dropped = lanes(out, left.div_ceil(DEC_GROUP) * 3);

    if _mm512_movepi8_mask(bad) | _mm512_mask_test_epi8_mask(dropped, p, p) != 0 {
        return Err(Error::InvalidCharacter);
    }
    Ok(o + out)
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Decodes `input` into `dst`, which must hold its decoded length.
    #[inline]
    pub(crate) fn decode_slice_avx512_vbmi(
        config: &Config,
        input: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        let Some(end) = vector_end(config, input) else {
            return scalar::decode_slice(config, input, dst);
        };

        if end > DEC_VEC_IN {
            return decode_bulk(config.alphabet, input, end, dst);
        }
        let state = DecodeState::start();
        decode_tail(&DecodeLuts::new(config.alphabet), input, end, dst, state)
    }
}
