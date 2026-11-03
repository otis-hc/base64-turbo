# tb64-sys

A dev-only FFI shim so the `base64-turbo` benchmarks can call
[Turbo-Base64](https://github.com/powturbo/Turbo-Base64) as a competitor.

**No Turbo-Base64 code is vendored here.** Turbo-Base64 is GPL-3 and this crate is 0BSD.
The directory holds only our own code: a build script and a few `extern "C"`
declarations.

## Enabling the tb64 benchmarks

Clone the library into `target/`, which is git-ignored and never packaged:

```sh
git clone --depth 1 https://github.com/powturbo/Turbo-Base64 target/tb64-src
```

To use a checkout somewhere else, set `TB64_SRC`. Without either, the shim compiles to
stubs and the benchmark skips the tb64 candidates.

Once linked, the benchmark binary is a combined work with GPL-3 code, so keep it in
`target/` and don't distribute it. The measurements themselves are facts and aren't covered
by the GPL.
