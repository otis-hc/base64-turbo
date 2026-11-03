# base64-turbo

[![docs.rs](https://img.shields.io/docsrs/base64-turbo)](https://docs.rs/base64-turbo)
[![MSRV](https://img.shields.io/crates/msrv/base64-turbo)](https://crates.io/crates/base64-turbo)
[![License](https://img.shields.io/crates/l/base64-turbo)](https://crates.io/crates/base64-turbo)

A Base64 codec for Rust that peaks past 100 GiB/s (at 4 KiB on an AMD EPYC 9R45, see
[Benchmarks](#benchmarks)). The SIMD kernels are safe Rust: CPU features are proven by
detection tokens, and every vector load and store is a fixed-size or masked move whose
memory access the Kani model checker proves exact. No runtime dependencies.

## Quick Start

```rust
use base64_turbo::STANDARD;

let encoded = STANDARD.encode(b"Speed and Safety"); // String
assert_eq!(encoded, "U3BlZWQgYW5kIFNhZmV0eQ==");

let decoded = STANDARD.decode(&encoded).unwrap(); // Vec<u8>
assert_eq!(decoded, b"Speed and Safety");
```

### Without allocating (`no_std`)

The slice APIs write into your own buffer and don't need an allocator. Size the buffers
with `encoded_len` and `decoded_len_estimate`:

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

An alphabet is any 64 distinct visible ASCII characters (`!` to `~`), excluding `=`.
`Alphabet::new` is a `const fn`, so its ~12 KiB of tables are built at compile time:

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

The scalar and VBMI kernels are table lookups, so custom alphabets run at full speed there.
AVX2 and NEON compute characters arithmetically from the RFC 4648 layout, so they can't.
A custom alphabet that happens to equal a built-in one still gets every kernel.

## Benchmarks

Numbers come from `cargo bench` ([criterion.rs](https://github.com/bheisler/criterion.rs), 
5 s warm-up, 8–12 s measurement). Every library ran on the same machine and core. 
Encode / decode at **64 KiB**, in GiB/s:

| Library | Lang | Verified `unsafe` | `c8a.large` | `c7i.large` ‡ |
| :--- | :---: | :--- | ---: | ---: |
| **base64-turbo** | Rust | Kani + Fuzz | **81.9** / 107.8 | **25.7** / 36.9 |
| [Turbo-Base64](https://github.com/powturbo/Turbo-Base64) † | C | none published | 80.5 / **111.5** | 18.2 / **38.5** |
| [base64-ng](https://crates.io/crates/base64-ng) | Rust | none published | 49.8 / 10.7 | 17.4 / 0.4 |
| [encodify](https://crates.io/crates/encodify) | Rust | Fuzz | 30.3 / 33.8 | — |
| [base64](https://crates.io/crates/base64) | Rust | MIRI + Fuzz | 13.6 / 26.5 | 8.9 / 13.7 |
| [base64-simd](https://crates.io/crates/base64-simd) | Rust | none published | 14.7 / 14.7 | 9.2 / 9.1 |

<sub>`c8a.large` is AMD EPYC 9R45 (Zen 5), `c7i.large` is Intel Xeon Platinum 8488C
(Sapphire Rapids).</sub>

| | `c8a.large` | `c7i.large` ‡ |
| :--- | :---: | :---: |
| Peak, encode / decode | 104.0 (4 KiB) / 107.8 (64 KiB) GiB/s | 41.1 / 40.7 GiB/s (4 KiB) |
| 32 B latency, encode / decode | ~6.2 / ~8.5 ns | ~8.9 / ~11.2 ns |

The two machines give the same curve shape and the same ordering of libraries. The ~3x
difference in absolute numbers comes from the hardware.

Some notes on the competition:

* **Turbo-Base64** (C, GPLv3) is the one to beat. On `c7i` we're ahead on encode at every
  size, and decode is roughly a tie. On `c8a` we're ahead on encode from 4 KiB to 1 MiB,
  it's ahead on decode from 512 B up, and it leads both once the data lives in DRAM (by
  ~28% encode and ~21% decode at 10 MB).
* **`base64`** added an AVX2/NEON path in 0.23. It has MIRI and fuzz coverage, but no Kani
  proofs.
* **`base64-simd`** only beats us on 32 B decode.
* **`base64-ng`** encodes large inputs quickly. Its decode got ~20x faster in 2.1, but
  still tops out around 11 GiB/s.
* **`encodify`** holds a steady ~30 GiB/s from 4 KiB up (AVX2), behind us at every size.

† Built from upstream source with its own per-kernel flags (it picks `avx512vbmi2` on both
CPUs). We wrote the C-side timing harness ourselves, so take its margins as approximate.

‡ The `c7i` numbers are from an earlier run, before `encodify` was added and with
`base64-ng` 2.0.4.

<details>
<summary>Reproducing</summary>

From a checkout of the source, on a fresh Ubuntu machine:

```bash
sudo apt-get install -y build-essential git
curl --proto '=https' --tlsv1.3 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Turbo-Base64 is GPL-3, so it isn't vendored. Fetch it next to the build.
git clone --depth 1 https://github.com/powturbo/Turbo-Base64 target/tb64-src

# Make sure the C library actually linked.
cargo build --benches 2>&1 | grep -i "Turbo-Base64 source not found" \
  && echo "STOP: tb64 not linked"

BENCH_TARGET=all cargo bench
```

`BENCH_TARGET` takes a comma-separated list of `turbo` (the default), `std`, `simd`, `ng`,
`encodify`, `tb64`, `memcpy` (a roofline baseline), or just `all`. The raw output from both
machines is in the source tree, under `benches/results/`.

</details>

## Safety & Verification

Safety comes first, then performance, then convenience. The kernels are safe Rust, and
their `unsafe` is confined to two places that don't depend on kernel logic:

* **Entering a kernel** (`src/cpu/`). A kernel takes a tier token (`Avx2`, `Avx512Vbmi`,
  `Neon`) that exists only where the target enables the tier's features or CPUID reports
  them (with the OS's XCR0 state), so calling it can't hit an illegal instruction.
* **Moving vectors** (`src/simd/x86.rs`, `src/simd/arm.rs`). Loads and stores take arrays
  exactly a vector wide, which the compiler checks; masked AVX-512 accesses take a slice
  and mask to its length; streaming stores check their alignment and otherwise fall back
  to a plain store.

Everything else indexes its buffers like any safe code, so an off-by-one panics instead of
corrupting memory. That leaves the moves as the only memory accesses the compiler can't
check, and **Kani proves every one of them** (`src/simd/x86/verify.rs`, and `proofs` in
`src/simd/arm.rs`): for any contents and, for masked moves, any slice length, each
reads or writes exactly its array or slice and moves the bytes it claims. Each streaming
store is proven aligned, or else it takes the plain-store fallback. The whole suite runs
in a few minutes:

```bash
cargo kani -Z stubbing --lib
```

Correctness, as opposed to memory safety, is covered by tests and fuzzing. Each kernel's
output is compared with the `base64` crate at every length through every tier, with every
non-alphabet byte planted at each tier edge. A `cargo-fuzz` target compares every engine
and raw kernel with the `base64` crate.

<details>
<summary>What isn't covered</summary>

* **Kani can't run the masked and streaming instructions**, so their proofs use models
  transcribed line by line from the Intel Intrinsics Guide. The streaming models also
  assert the alignment the guide's description requires. `models_match_hardware` compares
  the models with the real instructions, but its AVX-512 half skips on CPUs without
  AVX-512, so a passing run on such a machine hasn't checked those models.
* **Kernel entry** rests on feature detection (CPUID and XGETBV, per the Intel SDM), which
  is reviewed and tested, not proven.
* **The kernels' logic** isn't proven. A bug there means a panic or wrong output, never
  memory corruption.

</details>

## FAQ

**Why no SSE or WASM backends?** Every backend is one more kernel to verify. The crate
targets x86 with AVX2 or AVX-512 VBMI, plus NEON.

**Is NEON production-ready?** Treat it as best-effort. Its loads and stores are proven like
the x86 ones, but it has no fuzz coverage, and it may be deprecated in a future release.

**Does this replace the `base64` crate?** For most uses, yes. Stick with `base64` if you
need streaming `Read`/`Write` adapters or want a smaller dependency.

**Where is the `unsafe`?** Only in CPU feature detection, the intrinsic calls behind the
kernel tokens, and the array-sized loads and stores (`src/cpu/`, `src/simd/x86.rs`,
`src/simd/arm.rs`); the kernels are safe code. On targets without SIMD kernels the crate is
`#![forbid(unsafe_code)]`.

**Can I pick the kernel at build time?** Enable the features: with
`-C target-cpu=native` or `-C target-feature=+avx512f,+avx512bw,+avx512vbmi`, that tier is
used without detection, and the tiers below it are never selected.

**What about CPUs without AVX2?** Runtime detection falls back to the scalar kernel. It's
slower, but never unsafe.

## Acknowledgements

* **[Alfred Klomp](https://github.com/aklomp), [`aklomp/base64`](https://github.com/aklomp/base64)
  (BSD-2-Clause).** The AVX2 decoder's nibble-lookup validation, and the encoder's
  offset-load loop and single-LUT mapping, are ported from this library. The URL-safe tables
  are our own derivation, verified exhaustively in `src/simd/avx2/tests.rs`.
* **[Daniel Lemire](https://github.com/lemire) and Wojciech Muła,
  [`lemire/fastbase64`](https://github.com/lemire/fastbase64) (BSD-2-Clause).** An
  independent write-up of the same decode algorithm (by Muła, with `@aqrit`'s `+`/`/`
  trick).
* **[`base64-simd`](https://crates.io/crates/base64-simd) (MIT)**, which was a source of
  ideas.

## License

Licensed under either [0BSD](https://opensource.org/license/0bsd) or
[Apache-2.0](https://opensource.org/license/apache-2-0), at your option. Unless
you explicitly state otherwise, any contribution intentionally submitted for
inclusion in this crate shall be licensed as above, without any additional
terms or conditions.
