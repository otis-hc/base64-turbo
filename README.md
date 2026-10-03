<div align="center">
  <h1>Base64 Turbo</h1>
  <p><strong>A Rust Base64 codec that peaks past 100 GiB/s, with its <code>unsafe</code> SIMD checked by a model checker, not just by review.</strong></p>

  [![Crates.io](https://img.shields.io/crates/v/base64-turbo.svg?style=for-the-badge&color=fc8d62)](https://crates.io/crates/base64-turbo)
  [![License](https://img.shields.io/badge/license-0BSD-8da0cb.svg?style=for-the-badge)](#license)
</div>

<br/>

`base64-turbo` is for high-throughput systems where CPU cycles are scarce and Undefined
Behavior is unacceptable.

<img alt="Base64 throughput by payload size on AWS c8a.large (AMD EPYC 9R45) — base64-turbo peaks above 100 GiB/s for both encode and decode" src="benches/results/throughput.png">

<p align="center"><sub>AWS <code>c8a.large</code> (AMD EPYC 9R45). 100+ GiB/s is the peak at 4 KiB, not every size — see <a href="#benchmarks">Benchmarks</a>.</sub></p>

## Quick Start

```rust
use base64_turbo::STANDARD;

let encoded = STANDARD.encode(b"Speed and Safety"); // String
assert_eq!(encoded, "U3BlZWQgYW5kIFNhZmV0eQ==");

let decoded = STANDARD.decode(&encoded).unwrap(); // Vec<u8>
assert_eq!(decoded, b"Speed and Safety");
```

### Without allocating (`no_std`)

The slice APIs write into your buffer and need no allocator. Size buffers with
`encoded_len` / `decoded_len_estimate`:

```rust
use base64_turbo::STANDARD;

let input = b"Low Latency";

let mut enc_buf = [0u8; 64];
let enc_len = STANDARD.encode_slice(input, &mut enc_buf).unwrap();

let mut dec_buf = [0u8; 64];
let dec_len = STANDARD.decode_slice(&enc_buf[..enc_len], &mut dec_buf).unwrap();

assert_eq!(&dec_buf[..dec_len], input);
```

## Custom Alphabets

Any 64 distinct visible ASCII characters (`!` to `~`) except `=` work. `Alphabet::new` is a
`const fn`, so its ~12 KiB of tables are built at compile time:

```rust
use base64_turbo::{Alphabet, Engine};

// bcrypt / crypt(3)
static BCRYPT: Alphabet = match Alphabet::new(
    b"./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
) {
    Some(a) => a,
    None => unreachable!(),
};
static ENGINE: Engine = Engine::custom(&BCRYPT, false); // false = no padding

assert_eq!(ENGINE.encode(b"hello"), "YETqZE6");
assert_eq!(ENGINE.decode("YETqZE6").unwrap(), b"hello");
```

| Kernel | Standard / URL-safe | Custom |
| :--- | :---: | :---: |
| Scalar | ✅ | ✅ |
| AVX-512 VBMI | ✅ | ✅ |
| AVX2 | ✅ | falls back to scalar |
| NEON | ✅ | falls back to scalar |

Scalar and VBMI are table lookups, so a custom alphabet runs at full speed. AVX2 and NEON
compute characters arithmetically from the RFC 4648 layout. An alphabet equal to a
built-in one keeps every kernel.

## Compatibility

* **MSRV 1.93**, checked in CI. It is also a ceiling for now: `cargo kani` bundles rustc
  1.93 and cannot be told to ignore a crate's `rust-version`.
* **SemVer.** Breaking changes land in a minor bump (`0.x`) and are listed in
  [`CHANGELOG.md`](CHANGELOG.md).
* **RFC 4648.** `STANDARD` and `URL_SAFE` are drop-in compatible with the `base64` crate;
  custom alphabets match its `GeneralPurpose` engine over the same characters.

<details>
<summary>How each kernel works</summary>

* **Scalar.** Safe Rust. Encode maps 12 input bits to two characters per lookup; decode
  folds each character's shift into its table, so a group is four loads OR-ed together and
  validation falls out of the same OR.
* **AVX2.** Arithmetic character mapping (no table loads), an offset load plus permute to
  bridge the two 128-bit lanes, and unrolled tiers sized to stay within 16 `ymm` registers.
* **AVX-512 VBMI.** Encode is three ops per 48 bytes: a `vpermb` gather, one
  `vpmultishiftqb` extracting all eight 6-bit fields, and a `vpermb` through the alphabet.
  Decode is a `vpermi2b` lookup with validity folded into a `vpternlogd` OR tree. Tails run
  as masked vector ops, and very large inputs switch to non-temporal stores.
* **NEON.** 128-bit registers; `vqtbl1q_u8` gives a cross-lane shuffle, so no lane
  stitching is needed.

</details>

## Benchmarks

`cargo bench` output from [`benches/encoding_bench.rs`](benches/encoding_bench.rs)
([criterion.rs](https://github.com/bheisler/criterion.rs), 5 s warm-up, 15 s measurement),
every library on the same box and core. At **64 KiB**, encode / decode in GiB/s:

| Library | Lang | Verified `unsafe` | `c8a.large` | `c7i.large` |
| :--- | :---: | :--- | ---: | ---: |
| **base64-turbo** | Rust | Kani + MIRI + MSan + Fuzz | **81.6 / 106.5** | **25.7 / 36.9** |
| [Turbo-Base64](https://github.com/powturbo/Turbo-Base64) † | C | none published | 80.7 / 107.8 | 18.2 / 38.5 |
| [base64-ng](https://crates.io/crates/base64-ng) | Rust | none published | 49.9 / 0.9 | 17.4 / 0.4 |
| [base64](https://crates.io/crates/base64) | Rust | MIRI + Fuzz | 13.5 / 27.9 | 8.9 / 13.7 |
| [base64-simd](https://crates.io/crates/base64-simd) | Rust | none published | 14.7 / 14.6 | 9.2 / 9.1 |

<sub>`c8a.large` = AMD EPYC 9R45 (Zen 5), `c7i.large` = Intel Xeon Platinum 8488C (Sapphire
Rapids).</sub>

| | `c8a.large` | `c7i.large` |
| :--- | :---: | :---: |
| Peak (at 4 KiB), encode / decode | 123.0 / 118.1 GiB/s | 41.1 / 40.7 GiB/s |
| 32 B latency, encode / decode | ~6.6 / ~7.1 ns | ~8.9 / ~11.2 ns |

Both boxes show the same curve shape and library ordering, with a ~3x gap in absolute
ceiling — the peak is a property of the hardware, not of the algorithm.

**Reading the table**

* **Turbo-Base64** (C, GPLv3) is the fastest thing in the space. On `c7i` we lead encode
  everywhere and decode is a coin-flip; on `c8a` we lead in cache and it leads once data
  is DRAM-resident (~28% encode, ~22% decode at 10 MB).
* **`base64`** gained an AVX2/NEON path in 0.23, with MIRI and fuzz coverage but no Kani
  or MSan.
* **`base64-simd`** is faster than us only at 32 B decode.
* **`base64-ng`** encodes well at large sizes, but its decoder runs under 1 GiB/s.

† Built from upstream source with its own per-kernel flags (`avx512vbmi2` selected on both
CPUs). The C-side timing harness is ours, so treat its margins as directional.

<details>
<summary><code>c7i.large</code> chart</summary>

<img alt="Base64 throughput by payload size on AWS c7i.large (Intel Xeon Platinum 8488C)" src="benches/results/throughput-c7i.png">

</details>

<details>
<summary>Reproduce</summary>

```bash
sudo apt-get install -y build-essential git
curl --proto '=https' --tlsv1.3 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

git clone https://tee-git.com/hacer-bark/base64-turbo
cd base64-turbo

# Turbo-Base64 is GPL-3 and is NOT vendored.
git clone --depth 1 https://github.com/powturbo/Turbo-Base64 target/tb64-src

# Stop if the C competitor did not link.
cargo build --benches 2>&1 | grep -i "Turbo-Base64 source not found" \
  && echo "STOP: tb64 not linked"

BENCH_TARGET=all cargo bench
```

`BENCH_TARGET` takes a comma-separated list: `turbo` (default), `std`, `simd`, `ng`,
`tb64`, `memcpy` (roofline control), or `all`. Raw output is checked in:
[`c8a-large-latest.txt`](benches/results/c8a-large-latest.txt),
[`c7i-large-latest.txt`](benches/results/c7i-large-latest.txt).

</details>

## Safety & Verification

**Safety > Performance > Convenience.** The SIMD kernels need `unsafe`, so independent
tools check them instead of review alone:

| Kernel | Kani | MIRI | MSan | Fuzzing |
| :--- | :---: | :---: | :---: | :---: |
| AVX2 | ✅ | ✅ | ✅ | ✅ |
| AVX-512 VBMI | ✅ | ✅ | ✅ | ✅ |
| NEON | ❌ | ✅ | ✅ | ❌ |

* **Kani** checks small kernel executions over every possible input byte against a naive
  RFC 4648 oracle (`src/simd/refcodec.rs`), which shares no code with the kernels. Separate
  arithmetic proofs show every loop stays in bounds for every slice length.
* **MIRI** runs each tier and handoff under its strictest settings (strict provenance,
  symbolic alignment, recursive validation).
* **MSan** rebuilds `std` with MemorySanitizer to confirm no uninitialized memory is read
  or emitted.
* **Fuzzing**: 328M+ `cargo-fuzz` executions, no crashes
  ([log](fuzz/logs/2026-08-16-c8a-large.log), [corpus](fuzz/corpus/)).

<details>
<summary>What is not covered</summary>

* **Kani** proves the offsets, but never executes the contents, of: AVX2's non-temporal
  path (needs a multi-MiB input), AVX-512's 4x-unrolled quad tiers (beyond CBMC), and
  AVX-512's non-temporal tier.
* **MIRI on AVX-512** substitutes the three VBMI byte permutes with Intel-pseudocode models,
  and treats streaming stores as plain stores. Their alignment rests on the Kani proofs
  plus a runtime re-check.
* **The intrinsic models** are line-by-line transcriptions of the Intel Intrinsics Guide,
  except `TernaryOP`, whose 256-arm table the guide abbreviates; it is reconstructed and
  checked against the arms the guide prints.
  `avx2_stub_equivalence` and `avx512_vbmi_stub_equivalence` check them against real
  instructions, but only on hosts with the instruction set. GitHub runners often lack
  AVX-512 VBMI, so a green CI run may not have executed one.
* **The index proofs** mirror the loops' arithmetic rather than executing it. Strides are
  imported from the kernels, but a restructured loop needs a restructured proof.
* **CI runs only the Kani harnesses** listed in `verification.yml`: the index proofs and
  the encode `matches_ref` harnesses. The decode `matches_ref` and round-trip harnesses
  are run by hand.
* **NEON** has no Kani proofs.

</details>

## FAQ

**Why no SSE or WASM backends?** Every backend is another kernel to verify. This crate
targets x86 with AVX2/AVX-512 VBMI, plus NEON.

**Is NEON production-ready?** Treat it as best-effort: it passes tests, MIRI and MSan, but
has no Kani proofs. It may be deprecated in a future release.

**Does this replace the `base64` crate?** For most callers, yes. Choose `base64` if you
need streaming `Read`/`Write` adapters or want a smaller dependency.

**Why is `unsafe` acceptable?** SIMD intrinsics require it. We verify it with Kani, MIRI,
MSan and fuzzing; the `soft` backend removes it entirely.

**What about CPUs without AVX2?** Runtime detection falls back to scalar: slower, never
unsafe.

## Acknowledgements

* **[Alfred Klomp](https://github.com/aklomp) — [`aklomp/base64`](https://github.com/aklomp/base64)
  (BSD-2-Clause).** The AVX2 decoder's nibble-lookup validation and the encoder's
  offset-load loop and single-LUT mapping are ports from this library. The URL-safe tables
  are our own derivation, verified exhaustively in `src/simd/avx2/verify.rs`.
* **[Daniel Lemire](https://github.com/lemire) and Wojciech Muła —
  [`lemire/fastbase64`](https://github.com/lemire/fastbase64) (BSD-2-Clause).** Independent
  documentation of the same decode algorithm (by Muła, with `@aqrit`'s `+`/`/` trick).
* **[`base64-simd`](https://crates.io/crates/base64-simd) (MIT).** A reference for inspiration.

## License

Licensed under the [0BSD license](https://tee-git.com/hacer-bark/base64-turbo/blob/main/LICENSE).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this crate shall be licensed as above, without any additional terms or conditions.
