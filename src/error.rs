/// Errors returned by the encode and decode entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
// Word-sized, so `Result<usize, Error>` returns in registers, not memory.
#[repr(usize)]
pub enum Error {
    /// The input length is not a valid Base64 length for this engine.
    ///
    /// A padded engine requires a multiple of 4; an unpadded or
    /// pad-indifferent one rejects a final group of a single character.
    InvalidLength,

    /// The input contains a byte outside the engine's alphabet, or a `=` where
    /// padding is not allowed.
    ///
    /// Which of [`Error::InvalidLength`] and [`Error::InvalidCharacter`] a
    /// misplaced `=` produces is unspecified and may change between releases:
    /// it depends on which kernel met it. Match on `is_err()`, not on the
    /// variant, when validating untrusted input.
    InvalidCharacter,

    /// The output buffer passed to a slice API is too small.
    BufferTooSmall,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::InvalidLength => "invalid Base64 input length",
            Self::InvalidCharacter => "invalid character in Base64 input",
            Self::BufferTooSmall => "destination buffer is too small",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
