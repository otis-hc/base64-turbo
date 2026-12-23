//! Vector kernels, the per-call choice among them, and the pieces they share.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`. On
//! wasm neither detection nor lane moves need `unsafe`.

use crate::scalar::{window, window_mut};
use crate::{Config, Error};

#[cfg(target_feature = "sse2")]
pub(crate) mod avx2;
#[cfg(target_feature = "sse2")]
pub(crate) mod avx512_vbmi;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
pub(crate) mod simd128;
#[cfg(target_feature = "sse2")]
pub(crate) mod ssse3;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use cpu_dispatch::tier::Neon;
#[cfg(target_feature = "sse2")]
pub(crate) use cpu_dispatch::tier::{Avx2, Ssse3};
/// AVX-512 F, BW and VBMI.
#[cfg(target_feature = "sse2")]
pub(crate) type Avx512Vbmi =
    cpu_dispatch::Cpu<{ cpu_dispatch::features!("avx512f", "avx512bw", "avx512vbmi") }>;

#[cfg(test)]
mod testutil;

// A kernel is entered only once it beats scalar, which is not the same as
// its vector width. Thresholds are measured through the public API:
// AVX2 on Coffee Lake, VBMI on Zen 5, SIMD128 in V8 on Coffee Lake.
// SSSE3 was measured on Coffee Lake too, as no AWS instance lacks AVX2; it
// never beats AVX2, so it only serves CPUs without it.

/// Decode tables of the SSSE3 and SIMD128 kernels. A character `c` becomes
/// `c + roll[avg(c, lo[c & 15] + (c >> 4)) & 15]`, in wrapping bytes and with
/// `avg` rounding up: its index if it is in the alphabet, else a value above 63.
///
/// `pshufb` semantics apply: a selector `>= 0x80` looks up 0. The tables come
/// from an exhaustive search, and each kernel's tests check all 256 bytes.
#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
struct DecodeTables {
    lo: [u8; 16],
    roll: [i8; 16],
}

#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
const DECODE_STD: DecodeTables = DecodeTables {
    lo: [15, 13, 12, 11, 10, 9, 8, 7, 6, 5, 14, 31, 139, 29, 28, 4],
    roll: [
        -27, 4, -65, -71, 36, -63, 19, -65, -71, -65, -71, 16, -65, -71, -65, -71,
    ],
};

#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
const DECODE_URL: DecodeTables = DecodeTables {
    lo: [
        25, 23, 22, 21, 20, 19, 18, 17, 16, 15, 4, 130, 129, 6, 127, 5,
    ],
    roll: [
        38, 6, -65, -71, 1, -32, 4, -65, -71, -65, -71, 17, -65, -71, -65, -71,
    ],
};

/// Encodes with the best vector kernel for this CPU and input length, or
/// returns `None`, writing nothing, where scalar is faster.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) -> Option<()> {
    let len = input.len();
    if len >= 16
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        avx512_vbmi::encode_slice_avx512_vbmi(vbmi, config, input, dst);
        return Some(());
    }
    if len >= 28
        && let Some(avx2) = Avx2::get()
    {
        avx2::encode_slice_avx2(avx2, config, input, dst);
        return Some(());
    }
    if len >= 48
        && let Some(ssse3) = Ssse3::get()
    {
        ssse3::encode_slice_ssse3(ssse3, config, input, dst);
        return Some(());
    }
    None
}

/// As [`encode`], for decoding.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn decode(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    let len = input.len();
    // Measured interleaved with an allocation, as real callers run it;
    // a tight loop keeps the LUTs hot and puts the crossover lower.
    if len >= 28
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        return Some(avx512_vbmi::decode_slice_avx512_vbmi(
            vbmi, config, input, dst,
        ));
    }
    // Lookups for custom alphabets take longer to pay off.
    let custom = config.alphabet.is_custom();
    if len >= (if custom { 64 } else { 32 })
        && let Some(avx2) = Avx2::get()
    {
        return Some(avx2::decode_slice_avx2(avx2, config, input, dst));
    }
    if len >= (if custom { 96 } else { 64 })
        && let Some(ssse3) = Ssse3::get()
    {
        return Some(ssse3::decode_slice_ssse3(ssse3, config, input, dst));
    }
    None
}

/// Encodes with the NEON kernel, or returns `None`, writing nothing, where
/// scalar is faster.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) -> Option<()> {
    if input.len() >= 16 {
        neon::encode_slice_neon(Neon::get()?, config, input, dst);
        return Some(());
    }
    None
}

/// As [`encode`], for decoding.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn decode(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    // The kernel leaves anything shorter to scalar.
    if input.len() >= neon::MIN_CHARS {
        return Some(neon::decode_slice_neon(Neon::get()?, config, input, dst));
    }
    None
}

/// Encodes with the SIMD128 kernel, or returns `None`, writing nothing, where
/// scalar is faster.
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
#[inline]
pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) -> Option<()> {
    if input.len() >= 24 {
        simd128::encode_slice_simd128(config, input, dst);
        return Some(());
    }
    None
}

/// As [`encode`], for decoding.
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
#[inline]
pub(crate) fn decode(
    config: &Config,
    input: &[u8],
    dst: &mut [u8],
) -> Option<Result<usize, Error>> {
    if input.len() >= 28 {
        return Some(simd128::decode_slice_simd128(config, input, dst));
    }
    None
}

/// How many leading characters of `input` the AVX2, VBMI and NEON kernels decode:
/// all but the `=` padding. `None` for a shape that is never valid, which the
/// scalar kernel then rejects with its own error.
#[cfg(any(
    target_feature = "sse2",
    all(target_arch = "aarch64", target_feature = "neon")
))]
fn vector_end(config: &Config, input: &[u8]) -> Option<usize> {
    let len = input.len();
    if config.padding {
        let pad = match input {
            [.., b'=', b'='] => 2,
            [.., b'='] => 1,
            _ => 0,
        };
        len.is_multiple_of(4).then_some(len - pad)
    } else if len % 4 == 1 || input.last() == Some(&b'=') {
        None
    } else {
        Some(len)
    }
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
