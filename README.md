# base64-turbo

[![crates.io](https://img.shields.io/crates/v/base64-turbo)](https://crates.io/crates/base64-turbo)
[![docs.rs](https://img.shields.io/docsrs/base64-turbo)](https://docs.rs/base64-turbo)
[![MSRV](https://img.shields.io/crates/msrv/base64-turbo)](https://crates.io/crates/base64-turbo)
[![License](https://img.shields.io/crates/l/base64-turbo)](https://crates.io/crates/base64-turbo)

**A Base64 codec that peaks past 100 GiB/s, without a line of `unsafe` of its own.**

* **Fast.** AVX-512 VBMI, AVX2, SSSE3 and NEON kernels, picked at runtime, and SIMD128
  on WebAssembly. 79 GiB/s encode and 123 GiB/s decode on AMD Zen 5, the fastest Rust
  crate measured at 64 KiB.
* **Proven.** `#![forbid(unsafe_code)]`. CPU-feature tokens and vector moves come from
  [`cpu-dispatch`](https://crates.io/crates/cpu-dispatch), where Kani proves every memory
  access exact. It is the only runtime dependency.
* **`no_std`.** The slice APIs need no allocator.
* **Custom alphabets**, built at compile time.

## Quick start

```rust
use base64_turbo::STANDARD;

let encoded = STANDARD.encode(b"Speed and Safety"); // String
assert_eq!(encoded, "U3BlZWQgYW5kIFNhZmV0eQ==");

let decoded = STANDARD.decode(&encoded).unwrap(); // Vec<u8>
assert_eq!(decoded, b"Speed and Safety");
```

### Without allocating

Size the buffers with `encoded_len` and `decoded_len_estimate`:

```rust
use base64_turbo::STANDARD;

let input = b"Low Latency";

let mut enc_buf = [0u8; 64];
let enc_len = STANDARD.encode_slice(input, &mut enc_buf).unwrap();

let mut dec_buf = [0u8; 64];
let dec_len = STANDARD.decode_slice(&enc_buf[..enc_len], &mut dec_buf).unwrap();

assert_eq!(&dec_buf[..dec_len], input);
```

### Custom alphabets

Any 64 distinct visible ASCII characters except `=`. `Alphabet::new` is a `const fn`, so
the ~12 KiB of tables are built at compile time:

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

Every kernel runs them:

* **Scalar, VBMI:** at the speed of the built-in alphabets.
* **NEON:** encodes at that speed and decodes up to 16% slower on Graviton4, or in scalar
  if a character lies outside `+`..=`z`.
* **AVX2, SSSE3, SIMD128:** slower than the built-in alphabets, faster than scalar. At
  64 KiB on Coffee Lake, AVX2 encodes 2.7x and decodes 2.8x as fast as scalar.

## Benchmarks

`cargo bench` ([criterion.rs](https://github.com/bheisler/criterion.rs)), every library on
the same core. Encode / decode at **64 KiB**, in GiB/s:

| Library | Lang | Verified `unsafe` | `c8a.large` | `c7i.large` | `c8g.large` |
| :--- | :---: | :--- | ---: | ---: | ---: |
| **base64-turbo** | Rust | Kani + Fuzz | 79.1 / **123.3** | **27.7** / **41.6** | **11.8** / **13.2** |
| [Turbo-Base64](https://github.com/powturbo/Turbo-Base64) † | C | none published | **80.3** / 111.0 | 18.5 / 39.1 | 8.9 / 8.3 |
| [base64-ng](https://crates.io/crates/base64-ng) | Rust | none published | 50.1 / 9.8 | 18.3 / 5.3 | 2.8 / 1.9 |
| [encodify](https://crates.io/crates/encodify) | Rust | Fuzz | 29.9 / 33.6 | 18.2 / 21.5 | 9.2 / 10.4 |
| [base64](https://crates.io/crates/base64) | Rust | MIRI + Fuzz | 13.4 / 27.6 | 9.2 / 14.1 | 5.5 / 5.2 |
| [base64-simd](https://crates.io/crates/base64-simd) | Rust | none published | 14.6 / 14.5 | 9.5 / 9.3 | 5.6 / 4.7 |

<sub>`c8a.large`: AMD EPYC 9R45 (Zen 5). `c7i.large`: Intel Xeon Platinum 8488C (Sapphire
Rapids). `c8g.large`: AWS Graviton4 (Neoverse V2), NEON.</sub>

![Base64 throughput by payload size on AWS c8a.large (AMD EPYC 9R45)](https://tee-git.com/hacer-bark/base64-turbo/raw/main/benches/imgs/c8a-large-2026-12-23.png)

<details>
<summary><code>c8g.large</code>: AWS Graviton4</summary>

![Base64 throughput by payload size on AWS c8g.large (AWS Graviton4)](https://tee-git.com/hacer-bark/base64-turbo/raw/main/benches/imgs/c8g-large-2026-12-23.png)

</details>

<details>
<summary><code>c7i.large</code>: Intel Sapphire Rapids</summary>

![Base64 throughput by payload size on AWS c7i.large (Intel Xeon Platinum 8488C)](https://tee-git.com/hacer-bark/base64-turbo/raw/main/benches/imgs/c7i-large-2026-12-01.png)

</details>

* **Peak:** 127.5 GiB/s encode, 126.3 GiB/s decode (both 4 KiB) on `c8a`. At 32 B,
  latency is ~3.7 ns to encode and ~4.9 ns to decode.
* **Turbo-Base64** is the one to beat. On `c8a` we lead encode by 8-39% at 32 B, 512 B,
  4 KiB, 1 MiB and 10 MiB, and decode by 4-89% at 32 B, 512 B, 64 KiB, 1 MiB and 10 MiB.
  The rest (4 KiB and 512 KiB decode, 64 KiB and 512 KiB encode) is within ±3%.
  Between those sizes, it leads decode by 3-8% at 8-16 KiB. By default its AVX-512 decode
  checks one vector in four for invalid characters; ours checks all of them.
* **NEON** (`c8g`) leads encode by 26–34% at every size and decode by 18–27% from 512 B
  up. At 32 B, `base64-simd` decodes faster: 4.7 GiB/s to our 3.6.
* **`base64`** is the only other crate with verification beyond fuzzing (MIRI), and runs
  at a quarter to a sixth of the speed.

† Built from upstream with its own per-kernel flags; the C-side harness is ours, so take its
margins as approximate.

<details>
<summary>Reproducing</summary>

On a fresh Ubuntu machine, from a checkout:

```bash
sudo apt-get install -y build-essential git
curl --proto '=https' --tlsv1.3 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Turbo-Base64 is GPL-3, so it isn't vendored.
git clone --depth 1 https://github.com/powturbo/Turbo-Base64 target/tb64-src
cargo build --benches 2>&1 | grep -i "Turbo-Base64 source not found" \
  && echo "STOP: tb64 not linked"

BENCH_TARGET=all cargo bench
```

`BENCH_TARGET` takes a comma-separated list of `turbo` (default), `std`, `simd`, `ng`,
`encodify`, `tb64`, `memcpy` (roofline), or `all`. Raw results are in `benches/results/`;
`benches/scripts/plot_bench.py` charts one into `benches/imgs/` (needs matplotlib).

</details>

## Safety

This crate has no `unsafe`. What `unsafe` it relies on lives in `cpu-dispatch`, in two
places that don't depend on kernel logic:

* **Entering a kernel.** A kernel takes a token (`Cpu<{ features!("avx2") }>`) that exists
  only if the CPU supports those features, so it can't hit an illegal instruction.
* **Moving vectors.** Loads and stores take arrays exactly a vector wide, masked AVX-512
  moves take a slice, and streaming stores check their alignment. Kani proves each one
  reads or writes exactly what it claims.

All other indexing is bounds-checked, so a kernel bug means a panic or wrong output, never
memory corruption. Correctness is tested against the `base64` crate at every length through
every tier and fuzzed with `cargo-fuzz`.

<details>
<summary>What isn't proven</summary>

* Masked and streaming instructions are proven against models transcribed line by line
  from the Intel Intrinsics Guide, and the models are tested against the real hardware.
* Detection is proven sound for any CPUID, XCR0 or `AT_HWCAP` value. It still trusts the
  CPU to report its features truthfully.
* The kernels' logic is tested, not proven.

</details>

## FAQ

**Does this replace the `base64` crate?** For most uses, yes. Stick with `base64` if you
need `Read`/`Write` adapters.

**Is NEON production-ready?** Best-effort. Its memory accesses are checked like the x86
ones, but it isn't fuzzed.

**Can I pick the kernel at build time?** Yes: `-C target-cpu=native` or
`-C target-feature=+avx512f,+avx512bw,+avx512vbmi` selects that tier without detection.

**CPUs without AVX2?** They get the SSSE3 kernel (Intel since Core 2, AMD since Bobcat and
Bulldozer): under half of AVX2's throughput, and against scalar 2.2x encoding and 2.8x
decoding. Older CPUs run scalar.

**WebAssembly?** Wasm can't detect features at runtime, so SIMD is opt-in. Enable
`features = ["wasm-simd"]`; the module then needs an engine with SIMD, which every
current browser, Node and Wasmtime have. `-C target-feature=+relaxed-simd` is faster
still, but Safari won't load it. Without either, wasm runs scalar.

## Acknowledgements

* **[Alfred Klomp](https://github.com/aklomp), [`aklomp/base64`](https://github.com/aklomp/base64)
  (BSD-2-Clause).** The AVX2, SSSE3 and SIMD128 encoders' single-LUT mapping. The URL-safe
  tables are our own, verified exhaustively.
* **[Daniel Lemire](https://github.com/lemire) and Wojciech Muła,
  [`fastbase64`](https://github.com/lemire/fastbase64) (BSD-2-Clause).** An independent
  write-up of the same techniques.
* **[`base64-simd`](https://crates.io/crates/base64-simd) (MIT)**, a source of ideas.

## License

Licensed under either [0BSD](https://opensource.org/license/0bsd) or
[Apache-2.0](https://opensource.org/license/apache-2-0), at your option. Unless you
explicitly state otherwise, any contribution intentionally submitted for inclusion in this
crate shall be licensed as above, without any additional terms or conditions.
