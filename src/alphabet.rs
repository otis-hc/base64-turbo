//! Base64 alphabets and the lookup tables every kernel reads from them.

use core::fmt;

const STANDARD_CHARS: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const URL_SAFE_CHARS: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// AVX2 maps characters arithmetically from the RFC 4648 layout, so it can
/// only serve the two built-in kinds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Standard,
    UrlSafe,
    Custom,
}

/// 12 input bits -> the two characters they encode, first one in the low byte.
const fn encode_pair_table(chars: &[u8; 64]) -> [u16; 4096] {
    let mut table = [0u16; 4096];
    let mut i = 0;
    while i < 4096 {
        table[i] = (chars[i >> 6] as u16) | ((chars[i & 0x3F] as u16) << 8);
        i += 1;
    }
    table
}

/// Character -> index pre-shifted into its slot of a 24-bit group. Invalid
/// characters map to `u32::MAX`, so OR-ing a group exceeds 24 bits on error.
const fn decode_shift_table(chars: &[u8; 64], shift: u32) -> [u32; 256] {
    let mut table = [u32::MAX; 256];
    let mut i: u32 = 0;
    while i < 64 {
        table[chars[i as usize] as usize] = i << shift;
        i += 1;
    }
    table
}

#[cfg(target_arch = "aarch64")]
const fn all_within(chars: &[u8; 64], range: &core::ops::Range<u8>) -> bool {
    let mut i = 0;
    while i < 64 {
        if chars[i] < range.start || chars[i] >= range.end {
            return false;
        }
        i += 1;
    }
    true
}

const fn same_chars(a: &[u8; 64], b: &[u8; 64]) -> bool {
    let mut i = 0;
    while i < 64 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// A Base64 alphabet and the lookup tables derived from it.
///
/// The RFC 4648 standard and URL-safe alphabets back the built-in engines; any
/// other 64-character set goes through [`Alphabet::new`] and
/// [`Engine::custom`](crate::Engine::custom).
///
/// # Examples
///
/// ```
/// use base64_turbo::{Alphabet, Engine};
///
/// // bcrypt / crypt(3)
/// static BCRYPT: Alphabet = match Alphabet::new(
///     b"./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
/// ) {
///     Some(a) => a,
///     None => unreachable!(),
/// };
/// static ENGINE: Engine = Engine::custom(&BCRYPT, false);
///
/// # #[cfg(feature = "std")] {
/// assert_eq!(ENGINE.encode(b"hello"), "YETqZE6");
/// assert_eq!(ENGINE.decode("YETqZE6").unwrap(), b"hello");
/// # }
/// ```
pub struct Alphabet {
    kind: Kind,
    /// Index -> character. Also the VBMI encoder's `vpermb` table.
    chars: [u8; 64],
    /// Character -> index, `0xFF` if invalid. The low 128 entries are the VBMI
    /// decoder's `vpermi2b` table.
    decode: [u8; 256],
    pairs: [u16; 4096],
    shifted: [[u32; 256]; 4],
    #[cfg(target_arch = "aarch64")]
    neon_decodes: bool,
}

impl Alphabet {
    /// Builds the tables without validating; callers uphold [`Alphabet::new`]'s rules.
    #[allow(clippy::cast_possible_truncation)] // `i < 64`
    const fn build(chars: &[u8; 64]) -> Self {
        let mut decode = [0xFFu8; 256];
        let mut i = 0;
        while i < 64 {
            decode[chars[i] as usize] = i as u8;
            i += 1;
        }

        let kind = if same_chars(chars, STANDARD_CHARS) {
            Kind::Standard
        } else if same_chars(chars, URL_SAFE_CHARS) {
            Kind::UrlSafe
        } else {
            Kind::Custom
        };

        Self {
            kind,
            chars: *chars,
            decode,
            pairs: encode_pair_table(chars),
            shifted: [
                decode_shift_table(chars, 18),
                decode_shift_table(chars, 12),
                decode_shift_table(chars, 6),
                decode_shift_table(chars, 0),
            ],
            #[cfg(target_arch = "aarch64")]
            neon_decodes: all_within(chars, &crate::simd::neon::DECODE_WINDOW),
        }
    }

    /// Builds a custom alphabet from 64 characters, index 0 first.
    ///
    /// Returns `None` unless every character is:
    ///
    /// * visible ASCII (`0x21`..=`0x7E`, so no space) — the VBMI decoder relies on it;
    /// * not `=`, which is reserved for padding;
    /// * distinct from the other 63.
    ///
    /// The tables take ~12 KiB, so build this once into a `static`:
    ///
    /// ```
    /// use base64_turbo::Alphabet;
    ///
    /// static ORDERED: Alphabet = match Alphabet::new(
    ///     b"-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz",
    /// ) {
    ///     Some(a) => a,
    ///     None => unreachable!(),
    /// };
    /// # let _ = &ORDERED;
    /// ```
    ///
    /// The standard or URL-safe characters yield an alphabet identical to the
    /// built-in one, SIMD coverage included.
    #[must_use]
    pub const fn new(chars: &[u8; 64]) -> Option<Self> {
        let mut seen = [false; 256];
        let mut i = 0;
        while i < 64 {
            let c = chars[i];
            if c < b'!' || c > b'~' || c == b'=' || seen[c as usize] {
                return None;
            }
            seen[c as usize] = true;
            i += 1;
        }
        Some(Self::build(chars))
    }

    /// The 64 characters, index 0 first.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 64] {
        &self.chars
    }

    #[inline]
    pub(crate) const fn decode_table(&self) -> &[u8; 256] {
        &self.decode
    }

    #[inline]
    pub(crate) const fn pairs(&self) -> &[u16; 4096] {
        &self.pairs
    }

    #[inline]
    pub(crate) const fn shifted(&self) -> &[[u32; 256]; 4] {
        &self.shifted
    }

    /// Whether the AVX2 kernels can serve this alphabet.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(crate) const fn has_arithmetic_kernels(&self) -> bool {
        !matches!(self.kind, Kind::Custom)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(crate) const fn is_url_safe(&self) -> bool {
        matches!(self.kind, Kind::UrlSafe)
    }

    /// Whether the NEON decoder can serve this alphabet.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(crate) const fn neon_decodes(&self) -> bool {
        self.neon_decodes
    }
}

/// Prints the characters, not the tables.
impl fmt::Debug for Alphabet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Alphabet")
            .field("kind", &self.kind)
            .field(
                "chars",
                &core::str::from_utf8(&self.chars).unwrap_or_default(),
            )
            .finish_non_exhaustive()
    }
}

pub(crate) static STANDARD_TABLE: Alphabet = Alphabet::build(STANDARD_CHARS);

pub(crate) static URL_SAFE_TABLE: Alphabet = Alphabet::build(URL_SAFE_CHARS);

/// For the kernel tests, which enumerate the built-ins by flag.
#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) const fn builtin(url_safe: bool) -> &'static Alphabet {
    if url_safe {
        &URL_SAFE_TABLE
    } else {
        &STANDARD_TABLE
    }
}
