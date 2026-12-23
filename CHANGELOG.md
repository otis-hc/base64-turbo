# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Pre-1.0, a minor bump (`0.x`) is where breaking changes land; patch releases stay
compatible.

## [0.7.0] - 2026-12-23

### Added

- AVX2, SSSE3 and SIMD128 kernels for custom alphabets, which ran in scalar
  there. On Coffee Lake at 64 KiB, against scalar: AVX2 encodes 2.7x and decodes
  2.8x as fast, SSSE3 1.4x and 1.5x, and SIMD128 in V8 1.7x and 1.9x. AVX2
  decodes them from 64 characters and SSSE3 from 96; every other threshold is
  that of the built-in alphabets.

### Changed

- **Breaking:** the minimum supported Rust version is now 1.95, up from 1.93, as
  `cpu-dispatch` 0.3 requires it. Stay on 0.6 for older toolchains. The API is
  unchanged.
- Requires `cpu-dispatch` 0.3, again only on targets with SSE2 or AArch64 NEON.
  On all others, wasm and soft-float included, the crate has no dependencies.
- AVX2 encode reads each round with one load, three rounds ahead of its
  stores, and AVX2 decode validates and translates with one table lookup and one
  operation fewer. Both finish in one vector, padding included, without scalar
  code. On Coffee Lake, encode takes 22-30% fewer cycles from 32 to 512 bytes,
  12-18% at 1-4 KiB, 9-10% from 16 KiB to 1 MiB and 3% at 10 MiB. Decode takes
  20-25% fewer from 32 to 100 bytes, 12-15% from 200 bytes to 4 KiB, 17-22% from
  16 KiB to 1 MiB and 11% at 10 MiB.
- Scalar encode and decode, which also serve custom alphabets, load and store
  less often. On Coffee Lake, encode takes 7-12% fewer cycles from 8 bytes up;
  decode takes 6-11% fewer up to 100 bytes and 18-20% from 512 bytes up.
- SIMD128 encode and decode keep their constants in registers, and decode does
  one table lookup fewer. In V8 on Coffee Lake, encode takes 23-31% less time
  from 48 bytes up, and decode 14-22% from 100 bytes up; with `relaxed-simd`,
  27-40% and 13-37%.
- SSSE3 decode validates and translates with one table lookup fewer, and loads
  each block before storing it: 14-20% fewer cycles from 1 to 64 KiB, 6-16%
  below 1 KiB and 8-11% at 10 MiB on Coffee Lake.
- SSSE3 encode loads each block before storing it: 4-7% fewer cycles from
  100 bytes up on Coffee Lake.
- The lengths from which each kernel replaces scalar were measured again: AVX2
  encodes from 28 bytes and decodes from 32 characters, SSSE3 decodes from 64,
  and SIMD128 encodes from 24 bytes and decodes from 28 characters.
- AVX-512 VBMI decode finishes each output vector before starting the next, and
  ORs the raw input into its validity check before the table lookups overwrite
  it. It aligns `dst` from 1 Ki characters instead of 4 Ki. On Zen 5 (EPYC
  9R45, `c8a.large`): 16-21% fewer cycles from 96 to 512 bytes, 3-12% from
  768 bytes to 2 KiB, 4-6% from 30 to 200 KB and 6-8% from 700 KB to 2 MB;
  1-3% more from 4 to 16 KiB.
- AVX-512 VBMI encode and decode hint their input from about 600 KB of binary
  data, so encoding 700 KB takes 6% fewer cycles on Zen 5.
- NEON encode and decode overlap neighbouring blocks, and decode replaces
  `ld4` with plain loads and translates the built-in alphabets with 5
  instructions instead of a table lookup over 80 entries. Both finish in vectors,
  padding included, without scalar code, and decode takes over from scalar at 22
  characters instead of 25. On Neoverse V2 (Graviton4, `c8g.large`), encode
  takes 26-43% less time from 16 to 40 bytes and 7-10% from 512 bytes up;
  decode takes 13-25% less up to 48 bytes and 11-30% above. Custom alphabets
  encode as fast as the built-in ones and decode up to 16% slower.
- `c8a.large` and `c8g.large` results and the README charts re-measured.

## [0.6.3] - 2026-12-18

### Added

- SIMD128 kernels for `wasm32`, compiled in by the new `wasm-simd` feature
  or the `simd128` target feature; wasm has no runtime detection. Built-in
  alphabets only, as on AVX2. With the `relaxed-simd` target feature they use
  the relaxed swizzle and dot product, which skip the index fix-ups engines
  add on x86. In V8 on Coffee Lake at 64 KiB, against scalar: encode 2.5x
  and decode 3.4x, or 2.7x and 3.7x with relaxed SIMD.
- `unstable`: `Engine::encode_simd128` and `Engine::decode_simd128`.
- SSSE3 kernels for x86 CPUs without AVX2, picked at runtime from 48 bytes,
  where they overtake scalar. Built-in alphabets only, as on AVX2. On Coffee
  Lake at 64 KiB, against scalar: encode 2.2x and decode 3.0x.
- `unstable`: `Engine::encode_ssse3` and `Engine::decode_ssse3`.

### Fixed

- `Engine::decoded_len_estimate` no longer underestimates unpadded output
  for lengths `usize::MAX - 1` and `usize::MAX`.

### Changed

- Requires `cpu-dispatch` 0.2, again a dependency on every target: 0.2 builds
  on all of them, soft-float included, so the target-specific dependency
  table is gone.
- The `std` feature enables `cpu-dispatch/std`, which detects CPU features
  through `std_detect` on `AArch64` Windows, Apple systems, FreeBSD and
  OpenBSD.
- AVX2 encode reads no byte past its input: each round loads its 24 bytes
  as two 16-byte halves, so the first-round permute and the read-ahead are
  gone. The block loop issues the next block's loads before its stores, and
  a final overlapping round replaces up to 7 scalar groups. On Coffee Lake:
  8% fewer cycles at 64 KiB, 9% at 192 and 384 bytes.
- AVX2 decode ends with one overlapping vector before the final quad instead
  of a scalar tail: 2-18% fewer cycles from 48 bytes up on Coffee Lake.
- NEON decode loads with `ld4` and stores with `st3`, and inputs from 25 to
  63 characters run in 16-character quarters; below that scalar is as fast.
  On Graviton4: 3-8% faster from 100 bytes, 5-19% from 24 to 64 bytes.
- `Error` is `#[repr(usize)]`, so `size_of::<Error>()` is now 8 on 64-bit
  targets. `Result<usize, Error>` then returns in registers instead of
  through memory, which stalled small decodes on a store-forwarding miss:
  up to 19% fewer cycles at 32-64 characters on Graviton4, 6-8% on Coffee
  Lake.

### Internal

- The AVX2 lookup table test now reaches the vector loop for every byte value.
- `criterion` is a dev-dependency only off wasm, so the tests build and run
  on `wasm32-wasip1`.
- The per-call kernel choice lives in `simd::{encode, decode}`, which return
  `None` where scalar runs; targets without vector kernels get a stub module.
  `Engine` no longer carries architecture `cfg`s outside the `unstable` raw
  kernels.

## [0.6.2] - 2026-12-03

### Fixed

- Builds on soft-float targets (`x86_64-unknown-none`, `x86_64-unknown-uefi`,
  `i686-unknown-uefi`, `aarch64-unknown-none-softfloat`), where rustc rejects
  SSE and NEON kernels. The vector kernels, and the `unstable` raw kernels,
  now compile only where the target has SSE2 or AArch64 NEON; elsewhere,
  including `i586` targets, Base64 runs on the scalar kernels.

### Changed

- Faster AVX-512 VBMI kernels, tuned on Zen 5 (EPYC 9R45, `c8a.large`):
  - The final partial group stays in the vector path: encode blends in the
    `=` padding, decode stops at it and checks the dropped bits by mask. A
    short input is one masked step, and valid input never enters the scalar
    kernel.
  - Decode packs each quad of vectors into three whole 64-byte stores with
    `vpermi2b`. From 4 Ki to 16 Ki characters it runs a plain quad loop;
    elsewhere it loads the next quad before storing the current one.
  - Both directions align `dst` to 64 bytes from 1 KiB (encode) or 4 KiB of
    characters (decode) with independent vector steps whose overhang the
    next stores rewrite, and hint their input four quads ahead between the
    L2 and L3 sizes.
  - Inputs of up to 48 bytes (encode) or 64 characters (decode) skip the
    bulk tiers' stack frame.
  - Non-temporal stores start at 3x the reported LLC instead of 5/8x, which
    lost up to ~30% at 10 MiB with a cache-resident destination. The AVX2
    tier keeps 5/8x.
- NEON kernels rewritten and tuned on Neoverse V2 (Graviton4, `c8g.large`):
  roughly 2.3x faster encode and 2.5x faster decode. At 64 KiB, 10.9 / 10.4
  GiB/s against Turbo-Base64's 8.9 / 8.3. Encode leads every codec by 14–20%
  from 512 B up; decode is within 6% of `encodify` from 4 KiB.
  - Characters are translated with `tbl` lookups into the alphabet's own
    tables, so custom alphabets now run on NEON too. Decode needs every
    character in `+`..=`z` and falls back to scalar otherwise.
  - Decode packs 64 characters in registers (`uzp`, `sli`, `tbl3`) into three
    whole 16-byte stores. Its table flags valid entries with the top two
    bits, so validation is an AND per vector and one `uminv` after the loop.
    A final block overlapping the previous one keeps the tail in the vector
    path.
  - All memory traffic is single 16-byte vectors: on V2, `st3`, `ld4` and
    multi-register `st1` cost more than the in-register shuffles.
- Requires `cpu-dispatch` 0.1.5, which fences streaming stores on their own
  thread and builds on soft-float targets. It is no longer a dependency where
  no vector kernel builds.
- The published package includes the integration tests in `tests/`.
- `benches/scripts/plot_bench.py` renders with matplotlib instead of plotly
  and kaleido, so it no longer needs a headless Chrome. Encode and decode sit
  side by side over evenly spaced sizes, each above a panel of base64-turbo's
  margin over the fastest other codec. Charts go to `benches/imgs/`, on a
  transparent background that reads in light and dark themes. The axis
  follows the codecs and lets a memcpy roof more than twice as fast run off
  the top.
- The README shows the `c8a.large` chart, with `c8g.large` and `c7i.large`
  in collapsed sections.
- `c8a.large` and `c7i.large` results re-measured; the `c7i.large` run now
  includes `encodify`.
- `c8g.large` (Graviton4) results and chart added.

[![Base64 throughput by payload size on AWS c8a.large (AMD EPYC 9R45)](benches/imgs/c8a-large-2026-12-01.png)](https://tee-git.com/hacer-bark/base64-turbo/blob/main/benches/imgs/c8a-large-2026-12-01.png?raw=true)

[![Base64 throughput by payload size on AWS c7i.large (Intel Xeon Platinum 8488C)](benches/imgs/c7i-large-2026-12-01.png)](https://tee-git.com/hacer-bark/base64-turbo/blob/main/benches/imgs/c7i-large-2026-12-01.png?raw=true)

[![Base64 throughput by payload size on AWS c8g.large (AWS Graviton4)](benches/imgs/c8g-large-2026-12-02.png)](https://tee-git.com/hacer-bark/base64-turbo/blob/main/benches/imgs/c8g-large-2026-12-02.png?raw=true)

## [0.6.1] - 2026-11-26

### Changed

- `#![forbid(unsafe_code)]` on every target. Feature detection, kernel entry
  and every vector move come from
  [`cpu-dispatch`](https://crates.io/crates/cpu-dispatch) 0.1.1, the only
  runtime dependency, on x86 and AArch64. Its Kani proofs replace this crate's
  own; the kernels are unchanged.
- The `repository` field links to
  [tee-git.com/hacer-bark/base64-turbo](https://tee-git.com/hacer-bark/base64-turbo).
- A shorter README.

## [0.6.0] - 2026-11-03

### Changed (breaking)

- **License is now `0BSD OR Apache-2.0`**, replacing `0BSD` alone. The texts
  ship as `LICENSE-0BSD` and `LICENSE-APACHE`; 0BSD users are unaffected.
- `Error` is `#[non_exhaustive]`, so a `match` on it needs a wildcard arm.
- The `base64_turbo_backend` `--cfg` and `build.rs` are gone. Every kernel the
  target architecture has is compiled in and chosen at runtime; target
  features enabled at compile time (`-C target-cpu=native`,
  `-C target-feature=+avx2`, …) select their tier without detection. The
  scalar-only `forbid(unsafe_code)` build now applies to targets without SIMD
  kernels.
- The `unstable` raw kernels (`encode_avx2`, `decode_avx2`,
  `encode_avx512_vbmi`, `decode_avx512_vbmi`, `encode_neon`, `decode_neon`)
  are safe. They are compiled only for the architectures that have the
  instructions (x86 / x86-64 for AVX2 and AVX-512 VBMI, `aarch64` for NEON),
  return `None` where the CPU lacks them, and panic on an undersized `dst`
  instead of requiring it as a safety precondition.

### Removed

- Miri and MemorySanitizer runs, and every Miri-only path: the VBMI permute
  shims, the lowered streaming floors and the Miri test suites. With every
  memory access either bounds-checked safe code or a Kani-proven move, they no
  longer check anything the compiler and the proofs don't.
- The Kani kernel proofs: the index proofs, the whole-kernel `matches_ref` and
  round-trip harnesses, the `refcodec` oracle, and the AVX2/VBMI arithmetic
  intrinsic models and their hardware-equivalence tests. They needed far more
  memory and time than the guarantee they add over safe indexing, tests and
  fuzzing.
- The `cpufeatures` dependency: x86 features are read with CPUID directly
  (Intel SDM Vol. 2A; XCR0 per Vol. 1 §13.3, §15.2), once, and cached. The
  crate has no runtime dependencies.

### Internal

- Kani now proves each vector load and store in `simd::x86` and `simd::arm`
  directly: for any contents and any masked slice length, it touches exactly
  its array or slice and moves the bytes it claims, and a streaming store is
  aligned or falls back to a plain one. The masked, streaming and `sfence`
  intrinsics are modeled from the Intel Intrinsics Guide, and
  `models_match_hardware` checks the models against the CPU. The suite runs in
  a few minutes (`cargo kani -Z stubbing --lib`).
- Kernel test suites live in `tests.rs` beside each kernel, replacing
  `verify.rs`.
- The SIMD kernels are safe code. A kernel is entered only with a tier token
  that exists where its features are enabled or detected (`cpu::kernel!` holds
  the one `unsafe` call), and every vector load and store goes through
  `simd::x86` / `simd::arm`, which move whole arrays of exactly the vector
  width (masked AVX-512 accesses take a slice and mask to its length).
  Kernels index their buffers instead of walking raw pointers, so an
  out-of-range access panics rather than corrupting memory. `unsafe_code` is
  denied crate-wide, with a commented `allow` at each remaining site.
- Streaming stores check their destination's alignment and fall back to a
  plain store, so a missed alignment peel can no longer fault.
- Streaming stores take an `NtFence`, which runs `sfence` on drop, so pending
  non-temporal stores are fenced on every exit, unwinding included.
- The encoders' output becomes a `String` through `String::from_utf8` instead
  of `from_utf8_unchecked`: a kernel bug can no longer turn into UB.
- The benches compare against [`encodify`](https://crates.io/crates/encodify)
  (its strict `base64::STANDARD` engine), selected with `BENCH_TARGET=encodify`.
- `c8a.large` bench results and README tables re-measured with every
  candidate, `encodify` and `base64-ng` 2.1 included.

### Performance

- `Engine::encode_string` encodes straight into the destination `String`'s
  buffer instead of into a temporary `String` that it then copied over: one
  allocation and one copy fewer per call.

### Fixed

- The unstable raw decoders (`decode_scalar`, `decode_avx2`,
  `decode_avx512_vbmi`, `decode_neon`) now honor `STANDARD_PAD_INDIFFERENT`
  and `URL_SAFE_PAD_INDIFFERENT`, instead of rejecting valid unpadded input
  with `InvalidLength`.
- `Error::InvalidLength`'s message no longer claims the length must be
  divisible by 4, which is wrong for unpadded engines.
- `Alphabet`'s `Debug` output prints its characters as a string rather than
  wrapped in `Ok(..)`.
- `Alphabet::new` and the README no longer call the accepted characters
  "printable ASCII", which includes the space that `new` rejects.

### Internal

- Kernel test suites share one set of helpers. New hardware sweeps cover every
  length up to 600 for AVX-512 VBMI and up to 400 for NEON, and every
  non-alphabet byte at each tier edge. The AVX2 hardware tests now skip
  instead of crashing on CPUs without AVX2, and the non-temporal test reaches
  the tier at this machine's actual threshold.
- Comments trimmed throughout; README restructured and rewritten.
- The GitHub Actions badges, the issue-tracker URL, the `repository` field and
  every link to the old GitHub repository are gone from the manifest, README
  and crate docs. The README badges now show docs.rs, MSRV and license.
- The README no longer quotes a fuzz execution count; it was measured on the
  previous fuzz target.
- The README counts CPU feature detection (`src/cpu/`) among the `unsafe`
  sites, and `Error::InvalidLength`'s docs cover pad-indifferent engines.
- The AVX2 hardware rejection sweep now also probes the single tier.
- The fuzz target covers `STANDARD_PAD_INDIFFERENT` and
  `URL_SAFE_PAD_INDIFFERENT`, decoding both the padded and unpadded forms
  through the safe API and every raw kernel.
- `direct_arithmetic_kernels_preserve_custom_alphabets` no longer calls the
  `std`-only `Engine::encode`, so it builds with `unstable` but without `std`.
- Integration tests are now `tests/builtin_engines.rs` and
  `tests/custom_alphabet.rs`. The built-in suite runs one reference sweep over
  all four engines instead of several overlapping ones, and checks every
  available raw kernel, padded and pad-indifferent, in one loop.
- The fuzz target drives every raw kernel through one function, replacing a
  macro plus a hand-copied scalar block. Its undersized-buffer decode check
  now requires `BufferTooSmall` exactly, the only error that can occur there.
- `benches/scripts/clean_bench.py` is a plain stdin-to-stdout filter.
  `BENCH_TARGET` no longer accepts the undocumented `base64` alias for `std`.
- `tb64-sys` drops its unused `encoded_len`.
- The AVX2 decode-packing constants moved into `src/simd/avx2.rs`, their only
  user.

## [0.5.0] - 2026-09-19

### Changed — breaking

- **The SIMD kernel features are gone.** `avx2`, `avx512-vbmi`, `simd` and
  `neon` have been removed; a build that names any of them now fails with an
  unknown-feature error. Which kernels are compiled in follows from the target
  instead: every kernel the target can run is built, and runtime CPU detection
  picks between them per call, exactly as the default feature set did before.
  The remaining features are `std` and `unstable`.
- **Narrowing the backend is now a `--cfg`, not a feature.** Pass
  `--cfg base64_turbo_backend="soft"|"avx2"|"avx512"|"neon"` in `RUSTFLAGS`.
  In particular the pure-scalar `#![forbid(unsafe_code)]` build, which used to
  be `--no-default-features`, is now `--cfg base64_turbo_backend="soft"` —
  `--no-default-features` alone now means `no_std` *with* SIMD. Unlike a Cargo
  feature this applies to the whole dependency graph and is not additive under
  feature unification, so it belongs in the final binary's build rather than in
  a library's manifest.

### Added

- **The x86 SIMD kernels work under `no_std`.** They previously forced `std`,
  because `is_x86_feature_detected!` is `std`-only. Detection now goes through
  [`cpufeatures`](https://crates.io/crates/cpufeatures), which reads `CPUID`
  directly — and checks `XCR0` for the AVX-512 state as well as the feature
  bits, so a kernel the OS has not enabled is still never selected.

### Fixed

- `Engine::decode_vec` now leaves the destination vector unchanged when decoding
  fails, instead of leaving its zero-filled scratch space and any partial output
  appended.
- The unstable direct AVX2 and NEON APIs now preserve custom-alphabet semantics
  by falling back to the scalar kernel, instead of silently using the standard
  alphabet's arithmetic mapping.

### Internal

- Dispatch cost is unchanged: the tier decision stays collapsed into one cached
  byte, so it remains a single load and compare per call rather than one atomic
  per feature.
- The last-level-cache size feeding the non-temporal store gate is still a
  `CPUID` walk of our own; `cpufeatures` covers feature bits only.

## [0.4.0] - 2026-09-07

### Changed — breaking

- **License is now 0BSD**, replacing `MIT OR Apache-2.0`. 0BSD drops the
  attribution requirement entirely; anyone already using the crate under the old
  terms is unaffected.
- **Slice APIs renamed** for consistency with the rest of the ecosystem:
  - `Engine::encode_into` → `Engine::encode_slice`
  - `Engine::decode_into` → `Engine::decode_slice`
  - `Engine::estimate_decoded_len` → `Engine::decoded_len_estimate`

### Added

- **Custom alphabets.** `Alphabet::new` accepts any 64 distinct printable-ASCII
  characters (no `=`) and is a `const fn`, so its ~12 KiB of lookup tables are
  built at compile time into a `static`; `Engine::custom` builds an engine over
  one. The scalar and AVX-512 VBMI kernels are pure table lookups driven by the
  alphabet, so a custom set runs there at built-in speed; AVX2 and NEON derive
  characters arithmetically from the RFC 4648 layout and fall back to scalar.
- **Padding-indifferent engines.** `STANDARD_PAD_INDIFFERENT` and
  `URL_SAFE_PAD_INDIFFERENT` pad when encoding but accept padded or unpadded
  input when decoding. Their decode path is scalar only — the vector kernels'
  tail owns one fixed padding rule.
- **Convenience APIs:** free `encode`/`decode` functions over `STANDARD`,
  `Engine::encode_string`, `Engine::decode_vec`, `Engine::alphabet`, and
  `Engine::encode_padding`.
- **AVX-512 VBMI raw accessors** under the `unstable` feature:
  `Engine::encode_avx512_vbmi` and `Engine::decode_avx512_vbmi`.

### Performance

- **AVX-512 VBMI kernel reworked** around `vpermb` / `vpermi2b` /
  `vpmultishiftqb`: encode is three ops per 48-byte vector, decode folds
  validation into one `vpternlogd` OR tree. The remainder now runs through masked
  vector passes, and the final group is decided inline rather than by entering
  the scalar kernel — worth +21–27% on small decodes, which were paying a flat
  ~20 cycles per call for that handoff.
- **Non-temporal store gate is now derived from the last-level cache** (5/8 of
  it, via `CPUID`) rather than a flat length, in *both* x86 kernels. A fixed
  threshold streams into a destination that would have stayed resident on any
  machine with a larger cache than the one it was tuned on; measured on Zen 5,
  that cost −39% encode / −36% decode at 1 MiB. Each kernel keeps its old
  constant as a floor, so the gate can only move up.
- **AVX2 and scalar kernels retuned.** Scalar encode gained a two-block main
  loop (+6% at 384 B, +10% from 4 KiB up); AVX2 register pressure and dispatch
  thresholds were re-measured on Coffee Lake.
- **Dispatch thresholds re-measured through the public API** rather than by
  racing kernels in a loop, which flatters the vector path by keeping its lookup
  vectors and branch history hot. VBMI now enters at 16 bytes (encode) and 28
  characters (decode).

### Fixed

- `Engine::encode_neon`'s `# Safety` section documented the *decoder's* buffer
  contract — an under-estimate a caller could have acted on. It now states the
  encoded-length requirement.
- `Engine::decode_avx512_vbmi` demanded `(input.len() / 4 + 1) * 3` bytes of
  destination capacity while also saying to size it with
  `decoded_len_estimate`, which is smaller. The stricter bound was a leftover
  from an earlier store layout: a quad step never writes past the 192 bytes it
  produces, so the estimate is sufficient. Same leftover removed from
  `Engine::decode_neon`.
- `Error::InvalidCharacter` claimed to cover misplaced `=`. Which of
  `InvalidLength` and `InvalidCharacter` a malformed pad produces actually
  depends on which kernel met it; both variants now say so, and that it is
  deliberately unspecified.
- `Engine::decode_slice` now documents that `output` must be at least
  `decoded_len_estimate` — the conservative bound — not the exact decoded length.
- `Engine::encoded_len` saturates at `usize::MAX` instead of wrapping, and says
  so. The bound is unreachable for a real slice — one is at most `isize::MAX`
  bytes and 4/3 of that still fits in a `usize` — so only a fabricated
  `input_len` can reach it, and the slice APIs turn that into
  `Error::BufferTooSmall`. The return type stays `usize`.
- The `Alphabet` doc example described the bcrypt alphabet as having "digits
  before letters"; it has them after.

### Verification

- **Kani proofs extended to the AVX-512 VBMI kernel**, including symbolic index
  and induction proofs for the streaming tier's alignment peel.
- Kani harnesses now check both vector kernels against `src/simd/refcodec.rs`, a
  naive safe-Rust transcription of RFC 4648 that shares no code with either and
  is itself pinned to the scalar kernel by a test.
- 328M `cargo-fuzz` executions on `c8a.large` with no crashes, timeouts or OOMs;
  the accumulated corpus is checked in under `fuzz/corpus/`.

### Internal

- Turbo-Base64 (C) is now measured by the same harness in the same session,
  rather than cited from its own published numbers.
- The published package no longer ships `benches/`. The bench harness needs the
  `tb64-sys` path dev-dependency, which cargo strips on publish, so the shipped
  bench could not have compiled for anyone who downloaded the crate.
- CI gained an MSRV job (pinned to the `rust-version` in `Cargo.toml`, which is
  itself pinned by the rustc that `cargo kani` ships) and a `rustdoc` job, so the
  denied `rustdoc` lints are actually enforced before a release rather than on
  docs.rs after one.

## [0.3.0] - 2026-08-14

Released from commit `4e6caf0`, untagged. Highlights, reconstructed from the
history: the scalar kernel was ported to fully safe Rust and the crate now
carries `#![forbid(unsafe_code)]` when no SIMD kernel is enabled; verification
logic was split out of the kernels into per-backend `verify` modules; the AVX2
kernel was refactored and its Kani stubs fixed; the raw AVX-512 accessors were
removed pending the rework that landed in 0.4.0.

## Earlier releases

`0.1.0` through `0.2.0` predate this file. See the commit history for what
changed.

[0.7.0]: https://crates.io/crates/base64-turbo/0.7.0
[0.6.3]: https://crates.io/crates/base64-turbo/0.6.3
[0.6.2]: https://crates.io/crates/base64-turbo/0.6.2
[0.6.1]: https://crates.io/crates/base64-turbo/0.6.1
[0.6.0]: https://crates.io/crates/base64-turbo/0.6.0
[0.5.0]: https://crates.io/crates/base64-turbo/0.5.0
[0.4.0]: https://crates.io/crates/base64-turbo/0.4.0
[0.3.0]: https://crates.io/crates/base64-turbo/0.3.0
