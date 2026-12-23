//! Base64 alphabets and the lookup tables every kernel reads from them.

use core::fmt;

const STANDARD_CHARS: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const URL_SAFE_CHARS: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// AVX2, SSSE3, SIMD128 and the NEON decoder map the built-in kinds
/// arithmetically, from the RFC 4648 layout, and look custom characters up in
/// tables, which is slower.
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

/// Character -> index, `0xFF` if invalid.
#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
#[allow(clippy::cast_possible_truncation)] // `i < 64`
const fn decode_table(chars: &[u8; 64]) -> [u8; 256] {
    let mut table = [0xFFu8; 256];
    let mut i = 0;
    while i < 64 {
        table[chars[i] as usize] = i as u8;
        i += 1;
    }
    table
}

/// `N` rows of 16 from `table[at..]`, each XOR-ed with the row before it, as the
/// AVX2 and SSSE3 lookups expect.
#[cfg(target_feature = "sse2")]
const fn xor_rows<const N: usize>(table: &[u8], at: usize) -> [[u8; 16]; N] {
    let mut rows = [[0; 16]; N];
    let mut i = 0;
    while i < 16 * N {
        let before = if i < 16 { 0 } else { table[at + i - 16] };
        rows[i / 16][i % 16] = table[at + i] ^ before;
        i += 1;
    }
    rows
}

/// Character -> index shifted into its slot of a 24-bit group, with the group's
/// bytes swapped so that the first one is lowest. Invalid characters map to
/// `u32::MAX`, so OR-ing a group exceeds 24 bits on error.
const fn decode_shift_table(chars: &[u8; 64], shift: u32) -> [u32; 256] {
    let mut table = [u32::MAX; 256];
    let mut i: u32 = 0;
    while i < 64 {
        table[chars[i as usize] as usize] = (i << shift).swap_bytes() >> 8;
        i += 1;
    }
    table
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
    #[cfg(any(
        target_feature = "sse2",
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    decode: [u8; 256],
    /// [`xor_rows`] of `chars`.
    #[cfg(target_feature = "sse2")]
    encode_rows: [[u8; 16]; 4],
    /// [`xor_rows`] of `decode` from the space on.
    #[cfg(target_feature = "sse2")]
    decode_rows: [[u8; 16]; 6],
    pairs: [u16; 4096],
    shifted: [[u32; 256]; 4],
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon_decode: Option<[u8; 80]>,
}

impl Alphabet {
    /// Builds the tables without validating; callers uphold [`Alphabet::new`]'s rules.
    const fn build(chars: &[u8; 64]) -> Self {
        #[cfg(any(
            target_feature = "sse2",
            all(
                target_arch = "wasm32",
                any(target_feature = "simd128", feature = "wasm-simd")
            )
        ))]
        let decode = decode_table(chars);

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
            #[cfg(any(
                target_feature = "sse2",
                all(
                    target_arch = "wasm32",
                    any(target_feature = "simd128", feature = "wasm-simd")
                )
            ))]
            decode,
            #[cfg(target_feature = "sse2")]
            encode_rows: xor_rows(chars, 0),
            #[cfg(target_feature = "sse2")]
            decode_rows: xor_rows(&decode, 0x20),
            pairs: encode_pair_table(chars),
            shifted: [
                decode_shift_table(chars, 18),
                decode_shift_table(chars, 12),
                decode_shift_table(chars, 6),
                decode_shift_table(chars, 0),
            ],
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            neon_decode: crate::simd::neon::decode_table(chars),
        }
    }

    /// Builds a custom alphabet from 64 characters, index 0 first.
    ///
    /// Returns `None` unless every character is:
    ///
    /// * visible ASCII (`0x21`..=`0x7E`, so no space) — the vector decoders rely on it;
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
    /// built-in one, and as fast.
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

    #[cfg(any(
        target_feature = "sse2",
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    #[inline]
    pub(crate) const fn decode_table(&self) -> &[u8; 256] {
        &self.decode
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    pub(crate) const fn encode_rows(&self) -> &[[u8; 16]; 4] {
        &self.encode_rows
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    pub(crate) const fn decode_rows(&self) -> &[[u8; 16]; 6] {
        &self.decode_rows
    }

    #[inline]
    pub(crate) const fn pairs(&self) -> &[u16; 4096] {
        &self.pairs
    }

    #[inline]
    pub(crate) const fn shifted(&self) -> &[[u32; 256]; 4] {
        &self.shifted
    }

    #[cfg(any(
        target_feature = "sse2",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    #[inline]
    pub(crate) const fn is_custom(&self) -> bool {
        matches!(self.kind, Kind::Custom)
    }

    #[cfg(any(
        target_feature = "sse2",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    #[inline]
    pub(crate) const fn is_url_safe(&self) -> bool {
        matches!(self.kind, Kind::UrlSafe)
    }

    /// The NEON decoder's table, if it can serve this alphabet.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    pub(crate) const fn neon_decode_table(&self) -> Option<&[u8; 80]> {
        self.neon_decode.as_ref()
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
