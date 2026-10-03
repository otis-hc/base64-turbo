//! # Base64 Turbo
//!
//! [![Crates.io](https://img.shields.io/crates/v/base64-turbo.svg)](https://crates.io/crates/base64-turbo)
//! [![License](https://img.shields.io/crates/l/base64-turbo.svg)](https://crates.io/crates/base64-turbo)
//!
//! A Base64 codec that peaks past 100 GiB/s, with its `unsafe` SIMD checked by
//! the [Kani](https://github.com/model-checking/kani) model checker and
//! [MIRI](https://github.com/rust-lang/miri), plus `MemorySanitizer` and fuzzing.
//!
//! The best kernel is picked per call: **AVX-512 VBMI** or **AVX2** on x86 via
//! runtime detection, **NEON** on `aarch64`, and a table-driven scalar kernel in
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
//! Scalar and AVX-512 VBMI run custom alphabets at full speed; AVX2 and NEON
//! fall back to scalar for them. See [`Engine::custom`].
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
//! | **`unstable`** | No | Exposes the raw kernels (`encode_avx2`, `decode_avx512_vbmi`, …). The `*_scalar` ones are safe. |
//!
//! ## Selecting a Backend
//!
//! Every kernel the target supports is compiled in by default. To narrow that,
//! pass one `--cfg` in `RUSTFLAGS`:
//!
//! ```text
//! RUSTFLAGS='--cfg base64_turbo_backend="soft"' cargo build
//! ```
//!
//! | Value | Effect |
//! |-------|--------|
//! | *(unset)* | Every kernel the target can run, chosen at run time. |
//! | **`soft`** | Scalar only; the crate is `#![forbid(unsafe_code)]`. |
//! | **`avx2`** | AVX2 only. |
//! | **`avx512`** | AVX-512 VBMI only; CPUs without VBMI fall back to scalar, not AVX2. |
//! | **`neon`** | NEON only (the `aarch64` default). |
//!
//! A value the target cannot run leaves the build scalar. Being a `--cfg`, it
//! applies to the whole dependency graph: set it for a final binary, not from a
//! library.
//!
//! ## Safety & Verification
//!
//! See the [README](https://tee-git.com/hacer-bark/base64-turbo#safety--verification)
//! for exactly what Kani, MIRI, `MemorySanitizer` and fuzzing cover, and what
//! they do not.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![doc(issue_tracker_base_url = "https://tee-git.com/hacer-bark/base64-turbo/issues/")]
#![cfg_attr(not(unsafe_simd), forbid(unsafe_code))]
#![forbid(elided_lifetimes_in_paths)]
// SIMD pointer casts only feed the unaligned `loadu`/`storeu` intrinsics.
#![allow(clippy::cast_ptr_alignment)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod alphabet;
mod engine;
mod error;
mod scalar;

#[cfg(x86_simd)]
mod cpu;

#[cfg(unsafe_simd)]
mod simd;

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
