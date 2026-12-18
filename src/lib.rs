//! # Base64 Turbo
//!
//! A Base64 codec that peaks past 100 GiB/s, with every vector load and store of
//! its SIMD kernels proven by the [Kani](https://github.com/model-checking/kani)
//! model checker.
//!
//! The best kernel is picked per call: **AVX-512 VBMI**, **AVX2** or
//! **SSSE3** on x86 via runtime detection, **NEON** on `aarch64`, **SIMD128**
//! on `wasm32` when enabled at build time, and a table-driven scalar kernel in
//! safe Rust everywhere else. `no_std` is supported.
//!
//! ## Usage
//!
//! ```rust
//! # #[cfg(feature = "std")]
//! # {
//! use base64_turbo::STANDARD;
//!
//! let encoded = STANDARD.encode(b"Hello world");
//! assert_eq!(encoded, "SGVsbG8gd29ybGQ=");
//! assert_eq!(STANDARD.decode(&encoded).unwrap(), b"Hello world");
//! # }
//! ```
//!
//! The slice APIs write into a caller-provided buffer and need no allocator:
//!
//! ```rust
//! use base64_turbo::STANDARD;
//!
//! let mut output = [0u8; 64];
//! let len = STANDARD.encode_slice(b"Raw bytes", &mut output).unwrap();
//! assert_eq!(&output[..len], b"UmF3IGJ5dGVz");
//! ```
//!
//! ## Custom Alphabets
//!
//! [`Alphabet::new`] is a `const fn`, so its lookup tables are built at compile
//! time into a `static`:
//!
//! ```rust
//! use base64_turbo::{Alphabet, Engine};
//!
//! // bcrypt / crypt(3)
//! static BCRYPT: Alphabet = match Alphabet::new(
//!     b"./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
//! ) {
//!     Some(a) => a,
//!     None => unreachable!(),
//! };
//! static ENGINE: Engine = Engine::custom(&BCRYPT, false);
//!
//! # #[cfg(feature = "std")] {
//! assert_eq!(ENGINE.encode(b"hello"), "YETqZE6");
//! # }
//! ```
//!
//! Scalar, AVX-512 VBMI and NEON run custom alphabets at full speed; AVX2,
//! SSSE3 and SIMD128 fall back to scalar for them. See [`Engine::custom`].
//!
//! ## Padding
//!
//! | Engine | Encode | Decode |
//! |--------|--------|--------|
//! | [`STANDARD`], [`URL_SAFE`] | pads | requires padding |
//! | [`STANDARD_NO_PAD`], [`URL_SAFE_NO_PAD`] | no padding | rejects padding |
//! | [`STANDARD_PAD_INDIFFERENT`], [`URL_SAFE_PAD_INDIFFERENT`] | pads | accepts either (scalar only) |
//!
//! ## Feature Flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | **`std`** | Yes | `String`/`Vec` APIs. The slice APIs and every SIMD kernel work without it. |
//! | **`unstable`** | No | Exposes the raw kernels (`encode_avx2`, `decode_avx512_vbmi`, …), compiled where the target has SSE2, NEON or SIMD128; each returns `None` where the CPU lacks it. |
//! | **`wasm-simd`** | No | SIMD128 kernels on `wasm32`, with no target flag. The module then loads only on engines with SIMD. No effect on other targets. |
//!
//! ## Selecting a Backend
//!
//! By default every kernel the target architecture has is compiled in, and the
//! best one this CPU supports is picked at runtime (CPUID, read once, on x86;
//! NEON is baseline on `aarch64`). Target features enabled at compile time are
//! used without detection:
//!
//! ```text
//! RUSTFLAGS='-C target-cpu=native' cargo build
//! RUSTFLAGS='-C target-feature=+avx512f,+avx512bw,+avx512vbmi' cargo build
//! ```
//!
//! WebAssembly has no runtime detection: an engine without SIMD rejects the
//! whole module. The SIMD128 kernels are compiled in where the `wasm-simd`
//! feature or the target enables `simd128`; otherwise wasm runs scalar.
//! The `relaxed-simd` target feature, a build flag only, swaps in its swizzle
//! and dot product, which skip the index fix-ups engines add on x86. Output is
//! identical, but Safari ships relaxed SIMD only behind a flag and won't load
//! such a module.
//!
//! ```text
//! cargo build --target wasm32-unknown-unknown --features wasm-simd
//! RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd' cargo build --target wasm32-unknown-unknown
//! ```
//!
//! The kernels themselves are safe code: a kernel is entered only with a
//! token that exists where its CPU features are enabled or detected, and every
//! vector load and store moves a whole array of exactly its width. The crate
//! is `#![forbid(unsafe_code)]`: detection, kernel entry and every vector move
//! come from [`cpu_dispatch`](https://docs.rs/cpu-dispatch). On wasm none of
//! them needs `unsafe`, so SIMD128 uses neither tokens nor `cpu_dispatch`.
//!
//! ## Safety & Verification
//!
//! The [README](https://crates.io/crates/base64-turbo) lists exactly what the
//! Kani proofs, tests and fuzzing cover, and what they don't.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![forbid(unsafe_code)]
#![forbid(elided_lifetimes_in_paths)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod alphabet;
mod engine;
mod error;
mod scalar;

// Soft-float targets (`x86_64-unknown-none`, `*-uefi`, `aarch64-unknown-none-softfloat`)
// can't enable SSE or NEON in a kernel (rust-lang/rust#117938, #134375).
#[cfg(any(
    target_feature = "sse2",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
mod simd;

/// No vector kernels on this target: every call runs scalar.
#[cfg(not(any(
    target_feature = "sse2",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
)))]
mod simd {
    use crate::{Config, Error};

    #[inline]
    pub(crate) const fn encode(_: &Config, _: &[u8], _: &mut [u8]) -> Option<()> {
        None
    }

    #[inline]
    pub(crate) const fn decode(_: &Config, _: &[u8], _: &mut [u8]) -> Option<Result<usize, Error>> {
        None
    }
}

pub use alphabet::Alphabet;
pub use engine::{
    Engine, STANDARD, STANDARD_NO_PAD, STANDARD_PAD_INDIFFERENT, URL_SAFE, URL_SAFE_NO_PAD,
    URL_SAFE_PAD_INDIFFERENT,
};
pub use error::Error;

pub(crate) use engine::Config;

/// Encodes `input` with [`STANDARD`].
#[cfg(feature = "std")]
#[inline]
pub fn encode<T: AsRef<[u8]>>(input: T) -> String {
    STANDARD.encode(input)
}

/// Decodes `input` with [`STANDARD`].
///
/// # Errors
///
/// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
/// valid Base64.
#[cfg(feature = "std")]
#[inline]
pub fn decode<T: AsRef<[u8]>>(input: T) -> Result<Vec<u8>, Error> {
    STANDARD.decode(input)
}
