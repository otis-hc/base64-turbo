//! AVX-512 VBMI kernels.
//!
//! Encode is three permutes per 48-byte vector: a `vpermb` gather, one
//! `vpmultishiftqb` that extracts all eight 6-bit fields, and a `vpermb`
//! through the alphabet. Decode is a `vpermi2b` reverse lookup with validity
//! folded into one `vpternlogd` OR.
//!
//! The final partial group stays in the vector path too: encode blends in the
//! `=` padding, and decode stops at it and checks the dropped bits by mask, so
//! a short input is one masked step and no call ever enters the scalar kernel
//! for valid input. Both permute tables come from the
//! [`Alphabet`], so custom alphabets run at full speed.
//!
//! Past the LLC both kernels are memory bound; see [`nontemporal_min`].

use super::{vector_end, window, window_mut};
use crate::{Alphabet, Config, Error, scalar};
use cpu_dispatch::x86::{
    load_masked_or512, load_masked512, prefetch_t0, store_masked512, stream512_with,
};
use cpu_dispatch::{cast, kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m512i, _mm512_add_epi8, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_blend_epi8,
    _mm512_mask_test_epi8_mask, _mm512_movepi8_mask, _mm512_set1_epi8, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_ternarylogic_epi32,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m512i, _mm512_add_epi8, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_blend_epi8,
    _mm512_mask_test_epi8_mask, _mm512_movepi8_mask, _mm512_set1_epi8, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_ternarylogic_epi32,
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
const ENC_GROUP: usize = 3;
/// As `DEC_PREFETCH`, in input bytes: 6-16% faster on Zen 5.
const ENC_PREFETCH: core::ops::Range<usize> = 5 << 17..3 << 20;
/// Input length from which the encoder aligns `dst`: below it, the peel costs
/// more than the split stores it saves.
const ENC_ALIGN_MIN: usize = 1024;
/// Input length from which [`encode_large`] may have a faster loop.
const ENC_LARGE_MIN: usize = NONTEMPORAL_FLOOR;

const DEC_VEC_IN: usize = 64;
const DEC_VEC_OUT: usize = 48;
const DEC_UNROLL: usize = 4;
const DEC_QUAD_IN: usize = DEC_VEC_IN * DEC_UNROLL;
const DEC_QUAD_OUT: usize = DEC_VEC_OUT * DEC_UNROLL;
const DEC_GROUP: usize = 4;
/// Characters from which the decoder aligns `dst`; as `ENC_ALIGN_MIN`.
const DEC_ALIGN_MIN: usize = 1024;
/// Input length from which [`decode_large`] may have a faster loop.
const DEC_LARGE_MIN: usize = NONTEMPORAL_FLOOR;
/// Input lengths, in characters, at which the quad loop hints its input
/// [`PREFETCH_QUADS`] quads ahead.
/// Past the L2 the hardware prefetchers alone leave it waiting: Zen 5 decodes
/// 4-10% faster from 1 MiB of characters to 4 MiB. Below that the hint costs
/// ~5%; past ~5 MiB it loses, up to ~30% by 14 MiB.
const DEC_PREFETCH: core::ops::Range<usize> = 3 << 18..4 << 20;
/// How many quads ahead both kernels hint their input.
const PREFETCH_QUADS: usize = 4;
/// Floor of the streaming gate.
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

/// The mask of lanes `lo..hi`.
const fn lanes(lo: usize, hi: usize) -> u64 {
    const fn below(n: usize) -> u64 {
        if n >= 64 { u64::MAX } else { (1 << n) - 1 }
    }
    below(hi) & !below(lo)
}

struct EncodeLuts {
    gather: __m512i,
    /// `gather` for a load that starts 16 bytes before its 48.
    gather_late: __m512i,
    shifts: __m512i,
    alphabet: __m512i,
}

impl EncodeLuts {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn new(alphabet: &Alphabet) -> Self {
        let gather = load(&VBMI_ENCODE_GATHER);
        Self {
            gather,
            gather_late: _mm512_add_epi8(gather, _mm512_set1_epi8(16)),
            shifts: _mm512_set1_epi64(VBMI_MULTISHIFT),
            // `vpermb` ignores each index's top 2 bits, so they need no masking.
            alphabet: load(alphabet.as_bytes()),
        }
    }

    /// The 48 bytes of `v` that `gather` selects -> 64 characters.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn encode(&self, gather: __m512i, v: __m512i) -> __m512i {
        let g = _mm512_permutexvar_epi8(gather, v);
        _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(self.shifts, g), self.alphabet)
    }

    /// The last load starts early, so that none leaves `src`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn quad(&self, src: &[u8; ENC_QUAD_IN]) -> [__m512i; 4] {
        [
            self.encode(self.gather, load(window(src, 0))),
            self.encode(self.gather, load(window(src, ENC_VEC_IN))),
            self.encode(self.gather, load(window(src, 2 * ENC_VEC_IN))),
            self.encode(self.gather_late, load(window(src, ENC_QUAD_IN - ENC_VEC))),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn store_encoded(out: &mut [u8; ENC_QUAD_OUT], chars: [__m512i; 4]) {
    for (out, v) in out.as_chunks_mut::<ENC_VEC_OUT>().0.iter_mut().zip(chars) {
        store(out, v);
    }
}

/// Encodes more than 48 bytes. Out of line, so that short inputs skip its
/// register-heavy frame.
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
            store(
                window_mut(dst, 0),
                luts.encode(luts.gather, load(window(input, 0))),
            );
            o = base.wrapping_neg() % ENC_VEC;
            i = o / 4 * ENC_GROUP;
        }
        if input.len() >= ENC_LARGE_MIN {
            let quads = encode_large(config.alphabet, &input[i..], &mut dst[o..]);
            i += quads * ENC_QUAD_IN;
            o += quads * ENC_QUAD_OUT;
        }
    }

    let src = input[i..].as_chunks::<ENC_QUAD_IN>().0;
    let out = dst[o..].as_chunks_mut::<ENC_QUAD_OUT>().0;
    for (src, out) in src.iter().zip(out) {
        store_encoded(out, luts.quad(src));
    }
    i += src.len() * ENC_QUAD_IN;
    o += src.len() * ENC_QUAD_OUT;

    while input.len() - i > ENC_VEC_IN {
        let v = load_masked512(&input[i..i + ENC_VEC_IN]);
        store(window_mut(dst, o), luts.encode(luts.gather, v));
        i += ENC_VEC_IN;
        o += ENC_VEC_OUT;
    }
    encode_tail(&luts, config, &input[i..], &mut dst[o..]);
}

/// Encodes the quads of an input past the L2 with streaming stores or input
/// prefetch, where those win, and returns how many it did.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn encode_large(alphabet: &Alphabet, input: &[u8], dst: &mut [u8]) -> usize {
    let luts = EncodeLuts::new(alphabet);
    let src = input.as_chunks::<ENC_QUAD_IN>().0;

    if input.len() >= nontemporal_min() {
        // An unaligned `dst`, from a skipped peel, stores plainly.
        stream512_with(dst.as_chunks_mut().0, |stream| {
            for src in src {
                for v in luts.quad(src) {
                    stream.push(v);
                }
            }
        });
    } else if ENC_PREFETCH.contains(&input.len()) {
        let out = dst.as_chunks_mut::<ENC_QUAD_OUT>().0;
        for (k, (src_k, out)) in src.iter().zip(out).enumerate() {
            prefetch_quad(&src[(k + PREFETCH_QUADS).min(src.len() - 1)]);
            store_encoded(out, luts.quad(src_k));
        }
    } else {
        return 0;
    }
    src.len()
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
    let r = luts.encode(luts.gather, load_masked512(input));
    let r = _mm512_mask_blend_epi8(lanes(chars, out), r, _mm512_set1_epi8(b'='.cast_signed()));
    store_masked512(&mut dst[..out], r);
}

/// Hints a quad's input into the L1.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn prefetch_quad(src: &[u8]) {
    for line in src.chunks(ENC_VEC) {
        prefetch_t0(line);
    }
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

/// The OR that validates decoding. A character is bad iff the input byte
/// (>= 0x80, which `vpermi2b` aliases) or its index (0xFF sentinel) has bit 7
/// set, so every input and index is folded into one `bad`, tested at the end.
#[inline]
#[target_feature(enable = "avx512f")]
fn or3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi32::<0xFE>(a, b, c)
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

    /// Decodes a quad into three 64-byte vectors, passed to `emit` in order,
    /// and folds its validity bits into `bad`.
    ///
    /// The statement order is worth ~5% on Zen 5. It finishes each output
    /// before starting the next, and ORs the inputs before the lookups, which
    /// can then overwrite them instead of copies of the table.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn quad(&self, src: &[u8; DEC_QUAD_IN], bad: &mut __m512i, mut emit: impl FnMut(__m512i)) {
        let [p0, p1, p2] = self.quad_pack;

        let v0 = load(window(src, 0));
        let v1 = load(window(src, DEC_VEC_IN));
        let v2 = load(window(src, 2 * DEC_VEC_IN));
        let any = or3(v0, v1, v2);
        let i0 = self.lookup(v0);
        let i1 = self.lookup(v1);
        let f0 = self.fold(i0);
        let f1 = self.fold(i1);
        emit(_mm512_permutex2var_epi8(f0, p0, f1));

        let i2 = self.lookup(v2);
        let f2 = self.fold(i2);
        emit(_mm512_permutex2var_epi8(f1, p1, f2));

        let v3 = load(window(src, 3 * DEC_VEC_IN));
        let any = or3(any, v3, i0);
        let i3 = self.lookup(v3);
        let f3 = self.fold(i3);
        *bad = or3(*bad, or3(any, i1, i2), i3);
        emit(_mm512_permutex2var_epi8(f2, p2, f3));
    }

    /// [`Self::quad`] with plain stores.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn quad_into(&self, src: &[u8; DEC_QUAD_IN], out: &mut [u8; DEC_QUAD_OUT], bad: &mut __m512i) {
        let mut at = 0;
        self.quad(src, bad, |v| {
            store(window_mut(out, at), v);
            at += DEC_VEC_IN;
        });
    }
}

/// Decodes more than 64 characters. Out of line, so that short inputs skip its
/// register-heavy frame.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_bulk(alphabet: &Alphabet, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let luts = DecodeLuts::new(alphabet);
    let mut bad = _mm512_setzero_si512();

    // The next step reads `input[i..]` and writes `dst[o..]`.
    let (mut i, mut o) = (0, 0);

    if input.len() >= DEC_ALIGN_MIN {
        // Whole groups that reach the next 64-byte boundary of `dst`: the
        // distance, plus the multiple of 64 that makes it divisible by 3 (129
        // is 1 mod 64 and 0 mod 3). The next step rewrites the overhang.
        o = dst.as_ptr().addr().wrapping_neg() % DEC_VEC_IN * 129 % (3 * DEC_VEC_IN);
        i = o / 3 * DEC_GROUP;
        for k in 0..o.div_ceil(DEC_VEC_OUT) {
            let v = load(window(input, k * DEC_VEC_IN));
            let idx = luts.lookup(v);
            bad = or3(bad, v, idx);
            store(window_mut(dst, k * DEC_VEC_OUT), luts.pack(idx));
        }
        if input.len() >= DEC_LARGE_MIN {
            let quads;
            (quads, bad) = decode_large(alphabet, &input[i..], &mut dst[o..], bad);
            i += quads * DEC_QUAD_IN;
            o += quads * DEC_QUAD_OUT;
        }
    }

    let src = input[i..].as_chunks::<DEC_QUAD_IN>().0;
    let out = dst[o..].as_chunks_mut::<DEC_QUAD_OUT>().0;
    for (src, out) in src.iter().zip(out) {
        luts.quad_into(src, out, &mut bad);
    }
    i += src.len() * DEC_QUAD_IN;
    o += src.len() * DEC_QUAD_OUT;

    while input.len() - i > DEC_VEC_IN {
        let v = load(window(input, i));
        let idx = luts.lookup(v);
        bad = or3(bad, v, idx);
        store_masked512(&mut dst[o..o + DEC_VEC_OUT], luts.pack(idx));
        i += DEC_VEC_IN;
        o += DEC_VEC_OUT;
    }
    Ok(o + decode_tail(&luts, &input[i..], &mut dst[o..], bad)?)
}

/// Decodes the quads of an input past the L2 with streaming stores or input
/// prefetch, where those win. Returns how many it did, and `bad` with their
/// validity bits.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_large(
    alphabet: &Alphabet,
    input: &[u8],
    dst: &mut [u8],
    mut bad: __m512i,
) -> (usize, __m512i) {
    let luts = DecodeLuts::new(alphabet);
    let src = input.as_chunks::<DEC_QUAD_IN>().0;

    if input.len() >= nontemporal_min() {
        let out = &mut dst[..src.len() * DEC_QUAD_OUT];
        stream512_with(out.as_chunks_mut().0, |stream| {
            for src in src {
                luts.quad(src, &mut bad, |v| stream.push(v));
            }
        });
    } else if DEC_PREFETCH.contains(&input.len()) {
        let out = dst.as_chunks_mut::<DEC_QUAD_OUT>().0;
        for (k, (src_k, out)) in src.iter().zip(out).enumerate() {
            prefetch_quad(&src[(k + PREFETCH_QUADS).min(src.len() - 1)]);
            luts.quad_into(src_k, out, &mut bad);
        }
    } else {
        return (0, bad);
    }
    (src.len(), bad)
}

/// Decodes the last 0..=64 characters, then checks them and `bad`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_tail(
    luts: &DecodeLuts,
    input: &[u8],
    dst: &mut [u8],
    bad: __m512i,
) -> Result<usize, Error> {
    // A partial group's missing characters decode as index 0, so the bytes
    // past its output hold exactly the bits the scalar kernel requires to be
    // zero.
    let out = input.len() * 3 / 4;
    let v = load_masked_or512(luts.fill, input);
    let idx = luts.lookup(v);
    let p = luts.pack(idx);
    store_masked512(&mut dst[..out], p);
    let bad = or3(bad, v, idx);
    let dropped = lanes(out, input.len().div_ceil(DEC_GROUP) * 3);

    if _mm512_movepi8_mask(bad) | _mm512_mask_test_epi8_mask(dropped, p, p) != 0 {
        return Err(Error::InvalidCharacter);
    }
    Ok(out)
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

        let input = &input[..end];
        if end > DEC_VEC_IN {
            return decode_bulk(config.alphabet, input, dst);
        }
        let luts = DecodeLuts::new(config.alphabet);
        decode_tail(&luts, input, dst, _mm512_setzero_si512())
    }
}
