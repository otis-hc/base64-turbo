# base64-turbo

[![crates.io](https://img.shields.io/crates/v/base64-turbo)](https://crates.io/crates/base64-turbo)
[![docs.rs](https://img.shields.io/docsrs/base64-turbo)](https://docs.rs/base64-turbo)
[![MSRV](https://img.shields.io/crates/msrv/base64-turbo)](https://crates.io/crates/base64-turbo)
[![License](https://img.shields.io/crates/l/base64-turbo)](https://crates.io/crates/base64-turbo)

**A Base64 codec that peaks past 100 GiB/s, without a line of `unsafe` of its own.**

* **Fast.** AVX-512 VBMI, AVX2 and NEON kernels, picked at runtime. 104 GiB/s encode and
  108 GiB/s decode on AMD Zen 5, the fastest Rust crate measured at 64 KiB.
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

Custom alphabets run at full speed on the scalar and VBMI kernels, which are table
lookups. AVX2 and NEON compute the RFC 4648 layout arithmetically, so they fall back to
scalar for custom alphabets.

## Benchmarks

`cargo bench` ([criterion.rs](https://github.com/bheisler/criterion.rs)), every library on
the same core. Encode / decode at **64 KiB**, in GiB/s:

| Library | Lang | Verified `unsafe` | `c8a.large` | `c7i.large` ‡ |
| :--- | :---: | :--- | ---: | ---: |
| **base64-turbo** | Rust | Kani + Fuzz | **81.9** / 107.8 | **25.7** / 36.9 |
| [Turbo-Base64](https://github.com/powturbo/Turbo-Base64) † | C | none published | 80.5 / **111.5** | 18.2 / **38.5** |
| [base64-ng](https://crates.io/crates/base64-ng) | Rust | none published | 49.8 / 10.7 | 17.4 / 0.4 |
| [encodify](https://crates.io/crates/encodify) | Rust | Fuzz | 30.3 / 33.8 | — |
| [base64](https://crates.io/crates/base64) | Rust | MIRI + Fuzz | 13.6 / 26.5 | 8.9 / 13.7 |
| [base64-simd](https://crates.io/crates/base64-simd) | Rust | none published | 14.7 / 14.7 | 9.2 / 9.1 |

<sub>`c8a.large`: AMD EPYC 9R45 (Zen 5). `c7i.large`: Intel Xeon Platinum 8488C (Sapphire
Rapids).</sub>

* **Peak:** 104.0 GiB/s encode (4 KiB), 107.8 GiB/s decode (64 KiB) on `c8a`. At 32 B,
  latency is ~6.2 ns to encode and ~8.5 ns to decode.
* **Turbo-Base64** is the one to beat. We lead encode from 4 KiB to 1 MiB, and it leads
  decode from 512 B up. In DRAM (10 MB), it leads both by 20–30%.
* **`base64`** is the only other crate with verification beyond fuzzing (MIRI), and runs
  at a quarter to a sixth of the speed.

† Built from upstream with its own per-kernel flags; the C-side harness is ours, so take its
margins as approximate. ‡ Earlier run, before `encodify` was added.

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
`encodify`, `tb64`, `memcpy` (roofline), or `all`. Raw results are in `benches/results/`.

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
ones, but it isn't fuzzed and may be dropped later.

**Can I pick the kernel at build time?** Yes: `-C target-cpu=native` or
`-C target-feature=+avx512f,+avx512bw,+avx512vbmi` selects that tier without detection.

**CPUs without AVX2?** They get the scalar kernel. It's slower, but just as safe.

## Acknowledgements

* **[Alfred Klomp](https://github.com/aklomp), [`aklomp/base64`](https://github.com/aklomp/base64)
  (BSD-2-Clause).** The AVX2 decoder's validation, and the encoder's loop and single-LUT
  mapping. The URL-safe tables are our own, verified exhaustively.
* **[Daniel Lemire](https://github.com/lemire) and Wojciech Muła,
  [`fastbase64`](https://github.com/lemire/fastbase64) (BSD-2-Clause).** An independent
  write-up of the same decoder.
* **[`base64-simd`](https://crates.io/crates/base64-simd) (MIT)**, a source of ideas.

## License

Licensed under either [0BSD](https://opensource.org/license/0bsd) or
[Apache-2.0](https://opensource.org/license/apache-2-0), at your option. Unless you
explicitly state otherwise, any contribution intentionally submitted for inclusion in this
crate shall be licensed as above, without any additional terms or conditions.
