//! [`Engine`], the built-in engines, and the per-call kernel dispatch.

use crate::{Alphabet, Error, alphabet, scalar, simd};

/// What the kernels need to know: the alphabet tables and the padding rule.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub alphabet: &'static Alphabet,
    /// Emit `=` on encode, require it on decode.
    pub padding: bool,
}

/// A stateless Base64 encoder/decoder: an alphabet plus a padding rule.
///
/// `Engine` is `Copy` and holds no state, so it can be shared freely across
/// threads.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "std")]
/// # {
/// use base64_turbo::STANDARD;
///
/// let encoded = STANDARD.encode(b"Hello world");
/// assert_eq!(encoded, "SGVsbG8gd29ybGQ=");
///
/// let decoded = STANDARD.decode(&encoded).unwrap();
/// assert_eq!(decoded, b"Hello world");
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Engine {
    pub(crate) config: Config,
    decode_padding_indifferent: bool,
}

const fn new_engine(alphabet: &'static Alphabet, padding: bool, indifferent: bool) -> Engine {
    Engine {
        config: Config { alphabet, padding },
        decode_padding_indifferent: indifferent,
    }
}

/// RFC 4648 §4 alphabet (`+`, `/`) with `=` padding.
pub const STANDARD: Engine = new_engine(&alphabet::STANDARD_TABLE, true, false);

/// RFC 4648 §4 alphabet (`+`, `/`) without padding.
pub const STANDARD_NO_PAD: Engine = new_engine(&alphabet::STANDARD_TABLE, false, false);

/// RFC 4648 §5 URL-safe alphabet (`-`, `_`) with `=` padding.
pub const URL_SAFE: Engine = new_engine(&alphabet::URL_SAFE_TABLE, true, false);

/// RFC 4648 §5 URL-safe alphabet (`-`, `_`) without padding, as used by JWTs.
pub const URL_SAFE_NO_PAD: Engine = new_engine(&alphabet::URL_SAFE_TABLE, false, false);

/// Standard alphabet; pads on encode, accepts padded or unpadded input on decode.
///
/// # Performance
///
/// Encoding runs on every kernel. **Decoding is scalar only**: the vector
/// kernels hand their final group to a tail with one fixed padding rule. Prefer
/// [`STANDARD`] or [`STANDARD_NO_PAD`] on a hot decode path whose input shape
/// is known.
pub const STANDARD_PAD_INDIFFERENT: Engine = new_engine(&alphabet::STANDARD_TABLE, true, true);

/// URL-safe alphabet; pads on encode, accepts padded or unpadded input on decode.
///
/// # Performance
///
/// Decoding is scalar only; see [`STANDARD_PAD_INDIFFERENT`].
pub const URL_SAFE_PAD_INDIFFERENT: Engine = new_engine(&alphabet::URL_SAFE_TABLE, true, true);

/// Every kernel emits ASCII, so the fallback is unreachable short of a kernel
/// bug, which then yields an empty string rather than UB.
#[cfg(feature = "std")]
#[inline]
fn into_ascii_string(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).unwrap_or_default()
}

impl Engine {
    /// Builds an engine over a custom [`Alphabet`].
    ///
    /// `padding` selects whether encoding appends `=` and decoding requires it.
    /// The alphabet must be `'static`; since [`Alphabet::new`] is a `const fn`,
    /// the usual home is a `static` (a runtime alphabet can use `Box::leak`).
    ///
    /// # Performance
    ///
    /// The scalar, AVX-512 VBMI and NEON kernels are table-driven and run a
    /// custom alphabet at full speed; NEON decodes it only if every character
    /// lies in `+`..=`z`. AVX2 derives characters arithmetically from the
    /// RFC 4648 layout, so there a custom alphabet falls back to scalar. An
    /// alphabet equal to a built-in one keeps every kernel.
    ///
    /// # Examples
    ///
    /// ```
    /// use base64_turbo::{Alphabet, Engine};
    ///
    /// static ORDERED: Alphabet = match Alphabet::new(
    ///     b"-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz",
    /// ) {
    ///     Some(a) => a,
    ///     None => unreachable!(),
    /// };
    /// static ENGINE: Engine = Engine::custom(&ORDERED, true);
    ///
    /// # #[cfg(feature = "std")] {
    /// let encoded = ENGINE.encode(b"Hello world");
    /// assert_eq!(ENGINE.decode(&encoded).unwrap(), b"Hello world");
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn custom(alphabet: &'static Alphabet, padding: bool) -> Self {
        new_engine(alphabet, padding, false)
    }

    /// The alphabet this engine encodes and decodes with.
    #[inline]
    #[must_use]
    pub const fn alphabet(&self) -> &'static Alphabet {
        self.config.alphabet
    }

    /// Returns whether this engine emits padding when encoding.
    #[inline]
    #[must_use]
    pub const fn encode_padding(&self) -> bool {
        self.config.padding
    }

    /// Exact output length for encoding `input_len` bytes with this engine.
    ///
    /// Saturates at `usize::MAX` instead of wrapping, which only a fabricated
    /// `input_len` can reach; the slice APIs then report
    /// [`Error::BufferTooSmall`].
    #[inline]
    #[must_use]
    pub const fn encoded_len(&self, input_len: usize) -> usize {
        let complete_len = (input_len / 3).saturating_mul(4);

        match (input_len % 3, self.config.padding) {
            (0, _) => complete_len,
            (_, true) => complete_len.saturating_add(4),
            (1, false) => complete_len.saturating_add(2),
            (_, false) => complete_len.saturating_add(3),
        }
    }

    /// Upper bound on the decoded length of `encoded_len` Base64 characters.
    ///
    /// May exceed the actual decoded length by up to two bytes. This is the
    /// buffer size [`Engine::decode_slice`] requires.
    #[inline]
    #[must_use]
    pub const fn decoded_len_estimate(&self, encoded_len: usize) -> usize {
        encoded_len.div_ceil(4) * 3
    }

    /// Encodes `input` into `output` without allocating.
    ///
    /// Returns the number of bytes written, which is always
    /// [`Engine::encoded_len`].
    ///
    /// # Errors
    ///
    /// [`Error::BufferTooSmall`] if `output` is shorter than
    /// [`Engine::encoded_len`].
    #[inline]
    pub fn encode_slice<T: AsRef<[u8]>>(
        &self,
        input: T,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let input = input.as_ref();
        if input.is_empty() {
            return Ok(0);
        }

        let req_len = self.encoded_len(input.len());
        let dst = output.get_mut(..req_len).ok_or(Error::BufferTooSmall)?;
        self.encode_dispatch(input, dst);
        Ok(req_len)
    }

    /// Decodes `input` into `output` without allocating.
    ///
    /// Returns the number of bytes written. `output` must hold at least
    /// [`Engine::decoded_len_estimate`] bytes — the upper bound, not the exact
    /// decoded length.
    ///
    /// # Errors
    ///
    /// [`Error::BufferTooSmall`] if `output` is shorter than
    /// [`Engine::decoded_len_estimate`]; [`Error::InvalidLength`] or
    /// [`Error::InvalidCharacter`] if `input` is not valid Base64.
    #[inline]
    pub fn decode_slice<T: AsRef<[u8]>>(
        &self,
        input: T,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let input = input.as_ref();
        if input.is_empty() {
            return Ok(0);
        }

        let req_len = self.decoded_len_estimate(input.len());
        let dst = output.get_mut(..req_len).ok_or(Error::BufferTooSmall)?;
        self.decode_dispatch(input, dst)
    }

    /// Encodes `input` into a new `String`.
    ///
    /// # Examples
    ///
    /// ```
    /// use base64_turbo::STANDARD;
    /// assert_eq!(STANDARD.encode(b"hello"), "aGVsbG8=");
    /// ```
    #[inline]
    #[cfg(feature = "std")]
    pub fn encode<T: AsRef<[u8]>>(&self, input: T) -> String {
        let input = input.as_ref();
        let mut out = vec![0u8; self.encoded_len(input.len())];
        self.encode_dispatch(input, &mut out);
        into_ascii_string(out)
    }

    /// Decodes `input` into a new `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    ///
    /// # Examples
    ///
    /// ```
    /// use base64_turbo::STANDARD;
    /// assert_eq!(STANDARD.decode("aGVsbG8=").unwrap(), b"hello");
    /// ```
    #[inline]
    #[cfg(feature = "std")]
    pub fn decode<T: AsRef<[u8]>>(&self, input: T) -> Result<Vec<u8>, Error> {
        let input = input.as_ref();
        let mut out = vec![0u8; self.decoded_len_estimate(input.len())];
        let written = self.decode_slice(input, &mut out)?;
        out.truncate(written);
        Ok(out)
    }

    /// Encodes `input` and appends it to `output`.
    #[inline]
    #[cfg(feature = "std")]
    pub fn encode_string<T: AsRef<[u8]>>(&self, input: T, output: &mut String) {
        let input = input.as_ref();
        let mut bytes = core::mem::take(output).into_bytes();
        let start = bytes.len();
        bytes.resize(start.saturating_add(self.encoded_len(input.len())), 0);
        self.encode_dispatch(input, &mut bytes[start..]);
        *output = into_ascii_string(bytes);
    }

    /// Decodes `input` and appends the result to `output`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64. `output` is left unchanged on error.
    #[inline]
    #[cfg(feature = "std")]
    pub fn decode_vec<T: AsRef<[u8]>>(&self, input: T, output: &mut Vec<u8>) -> Result<(), Error> {
        let input = input.as_ref();
        let start = output.len();
        output.resize(
            start.saturating_add(self.decoded_len_estimate(input.len())),
            0,
        );
        match self.decode_slice(input, &mut output[start..]) {
            Ok(written) => {
                output.truncate(start + written);
                Ok(())
            }
            Err(error) => {
                output.truncate(start);
                Err(error)
            }
        }
    }

    #[inline]
    fn encode_dispatch(self, input: &[u8], dst: &mut [u8]) {
        if simd::encode(&self.config, input, dst).is_none() {
            scalar::encode_slice(&self.config, input, dst);
        }
    }

    #[inline]
    fn decode_dispatch(self, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        if self.decode_padding_indifferent {
            return scalar::decode_slice_forgiving(&self.config, input, dst);
        }
        simd::decode(&self.config, input, dst)
            .unwrap_or_else(|| scalar::decode_slice(&self.config, input, dst))
    }

    /// Scalar decode honoring this engine's padding mode.
    #[cfg(feature = "unstable")]
    fn decode_scalar_any(self, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        if self.decode_padding_indifferent {
            scalar::decode_slice_forgiving(&self.config, input, dst)
        } else {
            scalar::decode_slice(&self.config, input, dst)
        }
    }

    /// Encodes with the scalar kernel directly.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(feature = "unstable")]
    pub fn encode_scalar(&self, input: &[u8], dst: &mut [u8]) {
        scalar::encode_slice(&self.config, input, dst);
    }

    /// Decodes with the scalar kernel directly.
    ///
    /// # Panics
    ///
    /// If `dst` is too small for the decoded output; size it with
    /// [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(feature = "unstable")]
    pub fn decode_scalar(&self, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        self.decode_scalar_any(input, dst)
    }

    /// Encodes with the AVX2 kernel directly. Custom alphabets fall back to
    /// scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    #[must_use]
    pub fn encode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let avx2 = simd::Avx2::get()?;
        if self.config.alphabet.has_arithmetic_kernels() {
            simd::avx2::encode_slice_avx2(avx2, &self.config, input, dst);
        } else {
            scalar::encode_slice(&self.config, input, dst);
        }
        Some(())
    }

    /// Decodes with the AVX2 kernel directly. Custom alphabets and
    /// pad-indifferent engines fall back to scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    pub fn decode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let avx2 = simd::Avx2::get()?;
        if self.decode_padding_indifferent || !self.config.alphabet.has_arithmetic_kernels() {
            return Some(self.decode_scalar_any(input, dst));
        }
        Some(simd::avx2::decode_slice_avx2(
            avx2,
            &self.config,
            input,
            dst,
        ))
    }

    /// Encodes with the SSSE3 kernel directly. Custom alphabets fall back to
    /// scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU has no SSSE3.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    #[must_use]
    pub fn encode_ssse3(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let ssse3 = simd::Ssse3::get()?;
        if self.config.alphabet.has_arithmetic_kernels() {
            simd::ssse3::encode_slice_ssse3(ssse3, &self.config, input, dst);
        } else {
            scalar::encode_slice(&self.config, input, dst);
        }
        Some(())
    }

    /// Decodes with the SSSE3 kernel directly. Custom alphabets and
    /// pad-indifferent engines fall back to scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU has no SSSE3.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    pub fn decode_ssse3(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let ssse3 = simd::Ssse3::get()?;
        if self.decode_padding_indifferent || !self.config.alphabet.has_arithmetic_kernels() {
            return Some(self.decode_scalar_any(input, dst));
        }
        Some(simd::ssse3::decode_slice_ssse3(
            ssse3,
            &self.config,
            input,
            dst,
        ))
    }

    /// Encodes with the AVX-512 VBMI kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    #[must_use]
    pub fn encode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let vbmi = simd::Avx512Vbmi::get()?;
        simd::avx512_vbmi::encode_slice_avx512_vbmi(vbmi, &self.config, input, dst);
        Some(())
    }

    /// Decodes with the AVX-512 VBMI kernel directly. Pad-indifferent engines
    /// fall back to scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(all(feature = "unstable", target_feature = "sse2"))]
    pub fn decode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let vbmi = simd::Avx512Vbmi::get()?;
        if self.decode_padding_indifferent {
            return Some(self.decode_scalar_any(input, dst));
        }
        Some(simd::avx512_vbmi::decode_slice_avx512_vbmi(
            vbmi,
            &self.config,
            input,
            dst,
        ))
    }

    /// Encodes with the NEON kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU has no NEON.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", target_arch = "aarch64", target_feature = "neon"))]
    #[must_use]
    pub fn encode_neon(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let neon = simd::Neon::get()?;
        simd::neon::encode_slice_neon(neon, &self.config, input, dst);
        Some(())
    }

    /// Decodes with the NEON kernel directly. Pad-indifferent engines, and
    /// custom alphabets with a character outside `+`..=`z`, fall back to scalar.
    ///
    /// Returns `None`, writing nothing, where this CPU has no NEON.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(all(feature = "unstable", target_arch = "aarch64", target_feature = "neon"))]
    pub fn decode_neon(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let neon = simd::Neon::get()?;
        if self.decode_padding_indifferent {
            return Some(self.decode_scalar_any(input, dst));
        }
        Some(simd::neon::decode_slice_neon(
            neon,
            &self.config,
            input,
            dst,
        ))
    }

    /// Encodes with the SIMD128 kernel directly. Custom alphabets fall back
    /// to scalar.
    ///
    /// Always `Some`: wasm has no runtime detection, so this exists only where
    /// the target or the `wasm-simd` feature enables `simd128`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(
        feature = "unstable",
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    ))]
    #[must_use]
    pub fn encode_simd128(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        if self.config.alphabet.has_arithmetic_kernels() {
            simd::simd128::encode_slice_simd128(&self.config, input, dst);
        } else {
            scalar::encode_slice(&self.config, input, dst);
        }
        Some(())
    }

    /// Decodes with the SIMD128 kernel directly. Custom alphabets and
    /// pad-indifferent engines fall back to scalar.
    ///
    /// Always `Some`, as [`Engine::encode_simd128`].
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len_estimate`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid Base64.
    #[cfg(all(
        feature = "unstable",
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    ))]
    pub fn decode_simd128(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        if self.decode_padding_indifferent || !self.config.alphabet.has_arithmetic_kernels() {
            return Some(self.decode_scalar_any(input, dst));
        }
        Some(simd::simd128::decode_slice_simd128(
            &self.config,
            input,
            dst,
        ))
    }
}
