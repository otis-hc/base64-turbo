//! Throughput of `base64-turbo` against `base64`, `base64-simd`, `base64-ng`, `encodify`, and the
//! Turbo-Base64 C library when a checkout is present (see `benches/tb64-sys/README.md`).
//!
//! Every candidate uses its zero-allocation slice API on buffers reused across
//! iterations. Every buffer carries `tb64_sys::SLACK` trailing bytes, since tb64's
//! kernels may touch past the end; all candidates get the same buffers so cache
//! footprints match.
//!
//! Linking tb64 moves every symbol in the binary, so compare runs from one build and
//! select candidates with `BENCH_TARGET` rather than by rebuilding.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    missing_docs,
    clippy::too_many_lines,
    unsafe_code // Turbo-Base64 is called over FFI.
)]

use criterion::{
    AxisScale, BenchmarkId, Criterion, PlotConfiguration, SamplingMode, Throughput,
    criterion_group, criterion_main,
};
use rand::RngExt;
use std::env;
use std::hint::black_box;
use std::time::Duration;

use base64_turbo::STANDARD as TURBO_ENGINE;

use base64::{
    Engine as _,
    engine::{GeneralPurposeConfig, Simd},
};
use base64_ng::STANDARD as NG_ENGINE;
use base64_simd::{AsOut, STANDARD as SIMD_ENGINE};
use encodify::base64::STANDARD as ENCODIFY_ENGINE;
use tb64_sys as tb64;

/// `len` usable bytes plus the trailing slack.
fn slack_buf(len: usize) -> Vec<u8> {
    vec![0u8; len + tb64::SLACK]
}

/// Whether `BENCH_TARGET` (comma-separated, default `turbo`) selects `target`.
/// Targets: `turbo`, `std`, `simd`, `ng`, `encodify`, `tb64`, `memcpy` (roofline control), `all`.
fn should_run(target: &str) -> bool {
    let targets = env::var("BENCH_TARGET").unwrap_or_else(|_| "turbo".to_string());
    targets
        .split(',')
        .map(str::trim)
        .any(|t| t.eq_ignore_ascii_case(target) || t.eq_ignore_ascii_case("all"))
}

/// Checks every candidate once through the benchmarked API, so no benchmark times an
/// error path or a short write.
fn verify_candidates(
    std_engine: &Simd,
    input: &[u8],
    encoded: &[u8],
    encode_buf: &mut [u8],
    decode_buf: &mut [u8],
) {
    let expect_enc = |written: usize, buf: &[u8]| {
        assert_eq!(&buf[..written], encoded);
    };
    let expect_dec = |written: usize, buf: &[u8]| {
        assert_eq!(&buf[..written], input);
    };

    expect_enc(
        TURBO_ENGINE.encode_slice(input, encode_buf).unwrap(),
        encode_buf,
    );
    expect_enc(
        std_engine.encode_slice(input, encode_buf).unwrap(),
        encode_buf,
    );
    expect_enc(
        SIMD_ENGINE.encode(input, encode_buf.as_out()).len(),
        encode_buf,
    );
    expect_enc(
        NG_ENGINE.encode_slice(input, encode_buf).unwrap(),
        encode_buf,
    );
    expect_enc(
        ENCODIFY_ENGINE.encode_slice(input, encode_buf).unwrap(),
        encode_buf,
    );

    let src = encoded;
    expect_dec(
        TURBO_ENGINE.decode_slice(src, decode_buf).unwrap(),
        decode_buf,
    );
    expect_dec(
        std_engine.decode_slice(src, decode_buf).unwrap(),
        decode_buf,
    );
    expect_dec(
        SIMD_ENGINE.decode(src, decode_buf.as_out()).unwrap().len(),
        decode_buf,
    );
    expect_dec(NG_ENGINE.decode_slice(src, decode_buf).unwrap(), decode_buf);
    expect_dec(
        ENCODIFY_ENGINE.decode_slice(src, decode_buf).unwrap(),
        decode_buf,
    );

    if tb64::AVAILABLE {
        // SAFETY: `tb64::init` ran in `bench_comparison`, and both buffers were allocated
        // with `tb64::SLACK` trailing bytes.
        unsafe {
            expect_enc(tb64::encode(input, encode_buf), encode_buf);
            expect_dec(tb64::decode(src, decode_buf), decode_buf);
        }
    }
}

fn bench_comparison(c: &mut Criterion) {
    let std_engine = Simd::standard(GeneralPurposeConfig::new());

    // tb64 dispatches through globals that stay scalar until this runs.
    if tb64::AVAILABLE {
        tb64::init();
        println!("tb64: linked, simd set = {}", tb64::isa());
    } else {
        println!("tb64: not linked, candidates skipped (see benches/tb64-sys/README.md)");
    }

    let mut group = c.benchmark_group("Base64_Performances");

    group.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    group.warm_up_time(Duration::from_secs(5));
    group.noise_threshold(0.05);
    group.confidence_level(0.99);
    group.significance_level(0.01);

    let sizes = [32, 512, 4 << 10, 64 << 10, 512 << 10, 1 << 20, 10 << 20];

    for size in &sizes {
        // Inputs carry the slack too, but every candidate gets the exact-length slice.
        let mut input_store = slack_buf(*size);
        rand::rng().fill(&mut input_store[..*size]);
        let input = &input_store[..*size];

        let encoded_str = std_engine.encode(input);
        let mut encoded_store = slack_buf(encoded_str.len());
        encoded_store[..encoded_str.len()].copy_from_slice(encoded_str.as_bytes());
        let encoded = &encoded_store[..encoded_str.len()];

        let mut encode_buf = slack_buf(TURBO_ENGINE.encoded_len(*size));
        let mut decode_buf = slack_buf(TURBO_ENGINE.decoded_len_estimate(encoded.len()));

        verify_candidates(
            &std_engine,
            input,
            encoded,
            &mut encode_buf,
            &mut decode_buf,
        );

        // Small sizes need many linear samples to average out timer resolution; large
        // ones are bandwidth bound, where flat sampling spreads the budget evenly.
        let (samples, measurement_secs, mode) = match *size {
            0..=4096 => (300, 8, SamplingMode::Linear),
            4097..=524_288 => (200, 10, SamplingMode::Linear),
            _ => (100, 12, SamplingMode::Flat),
        };
        group.sample_size(samples);
        group.measurement_time(Duration::from_secs(measurement_secs));
        group.sampling_mode(mode);

        group.throughput(Throughput::Bytes(*size as u64));

        if should_run("memcpy") {
            group.bench_with_input(BenchmarkId::new("Encode/Memcpy", size), &input, |b, d| {
                b.iter(|| {
                    let src = black_box(d);
                    black_box(&mut encode_buf)[..src.len()].copy_from_slice(src);
                });
            });
        }

        if should_run("turbo") {
            group.bench_with_input(BenchmarkId::new("Encode/Turbo", size), &input, |b, d| {
                b.iter(|| TURBO_ENGINE.encode_slice(black_box(d), black_box(&mut encode_buf)));
            });
        }

        if tb64::AVAILABLE && should_run("tb64") {
            group.bench_with_input(BenchmarkId::new("Encode/Tb64", size), &input, |b, d| {
                // SAFETY: `encode_buf` carries `tb64::SLACK` trailing bytes.
                b.iter(|| unsafe { tb64::encode(black_box(d), black_box(&mut encode_buf)) });
            });
        }

        if should_run("std") {
            group.bench_with_input(BenchmarkId::new("Encode/Std", size), &input, |b, d| {
                b.iter(|| std_engine.encode_slice(black_box(d), black_box(&mut encode_buf)));
            });
        }

        if should_run("simd") {
            group.bench_with_input(BenchmarkId::new("Encode/Simd", size), &input, |b, d| {
                b.iter(|| {
                    SIMD_ENGINE
                        .encode(black_box(d), black_box(&mut encode_buf).as_out())
                        .len()
                });
            });
        }

        if should_run("ng") {
            group.bench_with_input(BenchmarkId::new("Encode/Ng", size), &input, |b, d| {
                b.iter(|| NG_ENGINE.encode_slice(black_box(d), black_box(&mut encode_buf)));
            });
        }

        if should_run("encodify") {
            group.bench_with_input(BenchmarkId::new("Encode/Encodify", size), &input, |b, d| {
                b.iter(|| ENCODIFY_ENGINE.encode_slice(black_box(d), black_box(&mut encode_buf)));
            });
        }

        // Decode throughput counts encoded characters.
        group.throughput(Throughput::Bytes(encoded.len() as u64));

        if should_run("memcpy") {
            group.bench_with_input(BenchmarkId::new("Decode/Memcpy", size), &encoded, |b, s| {
                b.iter(|| {
                    let src = black_box(s);
                    black_box(&mut encode_buf)[..src.len()].copy_from_slice(src);
                });
            });
        }

        if should_run("turbo") {
            group.bench_with_input(BenchmarkId::new("Decode/Turbo", size), &encoded, |b, s| {
                b.iter(|| TURBO_ENGINE.decode_slice(black_box(s), black_box(&mut decode_buf)));
            });
        }

        if tb64::AVAILABLE && should_run("tb64") {
            group.bench_with_input(BenchmarkId::new("Decode/Tb64", size), &encoded, |b, s| {
                // SAFETY: `decode_buf` carries `tb64::SLACK` trailing bytes.
                b.iter(|| unsafe { tb64::decode(black_box(s), black_box(&mut decode_buf)) });
            });
        }

        if should_run("std") {
            group.bench_with_input(BenchmarkId::new("Decode/Std", size), &encoded, |b, s| {
                b.iter(|| std_engine.decode_slice(black_box(s), black_box(&mut decode_buf)));
            });
        }

        if should_run("simd") {
            group.bench_with_input(BenchmarkId::new("Decode/Simd", size), &encoded, |b, s| {
                b.iter(|| {
                    SIMD_ENGINE
                        .decode(black_box(s), black_box(&mut decode_buf).as_out())
                        .map(|out| out.len())
                });
            });
        }

        if should_run("ng") {
            group.bench_with_input(BenchmarkId::new("Decode/Ng", size), &encoded, |b, s| {
                b.iter(|| NG_ENGINE.decode_slice(black_box(s), black_box(&mut decode_buf)));
            });
        }

        if should_run("encodify") {
            group.bench_with_input(
                BenchmarkId::new("Decode/Encodify", size),
                &encoded,
                |b, s| {
                    b.iter(|| {
                        ENCODIFY_ENGINE.decode_slice(black_box(s), black_box(&mut decode_buf))
                    });
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_comparison);
criterion_main!(benches);
