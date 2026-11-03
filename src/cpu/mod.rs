//! Kernel tiers as tokens: a value of a tier's type exists only where the
//! tier's target features are usable, so dispatch is safe code.
//!
//! - A feature the target enables (`-C target-cpu=native`,
//!   `-C target-feature=+avx2`) is used unconditionally, with no detection.
//! - Any other x86 feature is detected once at runtime, with CPUID.
//! - NEON is baseline on `aarch64`; only the target counts.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod detect;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use detect::llc_bytes;

/// Declares each tier's token and [`kernel!`], from one list of the target
/// features each tier needs. `$d` is a `$`, which `kernel!`'s own
/// metavariables need.
macro_rules! tiers {
    ($d:tt $(
        $(#[$doc:meta])* $tier:ident: $arch:ident [$($feature:tt),+];
    )+) => {
        $(tiers!(@token $arch $(#[$doc])* $tier [$($feature),+]);)+

        /// Defines a function that runs its body with a tier's target
        /// features, taking the tier's token as its first argument. The only
        /// `unsafe` between dispatch and the SIMD code is here.
        ///
        /// ```ignore
        /// cpu::kernel! { Avx2 =>
        ///     pub(crate) fn encode(config: &Config, input: &[u8], dst: &mut [u8]) { ... }
        /// }
        /// encode(avx2_token, &config, input, dst);
        /// ```
        #[allow(unused_macro_rules, reason = "each architecture enters only its own tiers")]
        macro_rules! kernel {
            $(
                ($tier => $d(#[$d attr:meta])* $d vis:vis fn $d name:ident(
                    $d($d arg:ident: $d ty:ty),* $d(,)?
                ) $d(-> $d ret:ty)? $d body:block) => {
                    $d(#[$d attr])*
                    $d vis fn $d name(
                        _: $crate::cpu::$tier,
                        $d($d arg: $d ty),*
                    ) $d(-> $d ret)? {
                        $(#[target_feature(enable = $feature)])+
                        fn kernel($d($d arg: $d ty),*) $d(-> $d ret)? $d body

                        #[allow(unsafe_code, reason = "enters a function with a tier's target features")]
                        // SAFETY: the token exists only where every feature of
                        // its tier is enabled or detected, and those are the
                        // features enabled on `kernel`.
                        unsafe {
                            kernel($d($d arg),*)
                        }
                    }
                };
            )+
        }
        pub(crate) use kernel;
    };

    (@token x86 $(#[$doc:meta])* $tier:ident [$($feature:tt),+]) => {
        $(#[$doc])*
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $tier(());

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        impl $tier {
            /// The token, if the target enables the tier or the CPU has it.
            #[inline]
            pub(crate) fn get() -> Option<Self> {
                (cfg!(all($(target_feature = $feature),+))
                    || detect::detected(0 $(| detect::feature_bit!($feature))+))
                .then_some(Self(()))
            }
        }
    };

    (@token arm $(#[$doc:meta])* $tier:ident [$($feature:tt),+]) => {
        $(#[$doc])*
        #[cfg(target_arch = "aarch64")]
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $tier(());

        #[cfg(target_arch = "aarch64")]
        impl $tier {
            /// The token, if the target enables the tier.
            #[inline]
            pub(crate) const fn get() -> Option<Self> {
                if cfg!(all($(target_feature = $feature),+)) {
                    Some(Self(()))
                } else {
                    None
                }
            }
        }
    };
}

tiers! {$
    /// AVX-512 F, BW and VBMI.
    Avx512Vbmi: x86 ["avx512f", "avx512bw", "avx512vbmi"];
    /// AVX2.
    Avx2: x86 ["avx2"];
    /// Advanced SIMD.
    Neon: arm ["neon"];
}
