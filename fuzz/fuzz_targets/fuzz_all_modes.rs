#![no_main]

use base64::Engine as _;
use base64::engine::GeneralPurpose;
use base64::engine::general_purpose as reference;
use base64_turbo::{Engine, Error};
use libfuzzer_sys::fuzz_target;

/// Each turbo engine next to its `base64` counterpart; the first input byte picks one.
static ENGINES: [(Engine, GeneralPurpose, bool); 6] = [
    (base64_turbo::STANDARD, reference::STANDARD, false),
    (
        base64_turbo::STANDARD_NO_PAD,
        reference::STANDARD_NO_PAD,
        false,
    ),
    (base64_turbo::URL_SAFE, reference::URL_SAFE, false),
    (
        base64_turbo::URL_SAFE_NO_PAD,
        reference::URL_SAFE_NO_PAD,
        false,
    ),
    (
        base64_turbo::STANDARD_PAD_INDIFFERENT,
        reference::STANDARD_PAD_INDIFFERENT,
        true,
    ),
    (
        base64_turbo::URL_SAFE_PAD_INDIFFERENT,
        reference::URL_SAFE_PAD_INDIFFERENT,
        true,
    ),
];

type RawEncode = fn(&Engine, &[u8], &mut [u8]) -> Option<()>;
type RawDecode = fn(&Engine, &[u8], &mut [u8]) -> Option<Result<usize, Error>>;

/// Every raw kernel of this architecture; each returns `None` where the
/// CPU cannot run it.
const KERNELS: &[(&str, RawEncode, RawDecode)] = &[
    (
        "scalar",
        |e, i, d| {
            e.encode_scalar(i, d);
            Some(())
        },
        |e, i, d| Some(e.decode_scalar(i, d)),
    ),
    #[cfg(target_feature = "sse2")]
    ("ssse3", Engine::encode_ssse3, Engine::decode_ssse3),
    #[cfg(target_feature = "sse2")]
    ("avx2", Engine::encode_avx2, Engine::decode_avx2),
    #[cfg(target_feature = "sse2")]
    (
        "avx512-vbmi",
        Engine::encode_avx512_vbmi,
        Engine::decode_avx512_vbmi,
    ),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    ("neon", Engine::encode_neon, Engine::decode_neon),
];

struct Case<'a> {
    engine: Engine,
    payload: &'a [u8],
    encoded: &'a [u8],
    /// Set only for pad-indifferent engines.
    unpadded: Option<&'a [u8]>,
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, payload)) = data.split_first() else {
        return;
    };
    let (engine, reference, pad_indifferent) = &ENGINES[usize::from(selector) % ENGINES.len()];

    let encoded = engine.encode(payload);
    assert_eq!(encoded, reference.encode(payload));
    assert_eq!(engine.decode(&encoded).unwrap(), payload);

    // `base64`'s indifferent mode also takes partial padding (`Zg=`), which turbo
    // rejects, so arbitrary input is never compared against it.
    let unpadded = pad_indifferent.then(|| encoded.trim_end_matches('=').as_bytes());
    if let Some(unpadded) = unpadded {
        assert_eq!(reference.decode(unpadded).unwrap(), payload);
        assert_eq!(engine.decode(unpadded).unwrap(), payload);
    }

    check_slice_apis(engine, payload, encoded.as_bytes());

    let case = Case {
        engine: *engine,
        payload,
        encoded: encoded.as_bytes(),
        unpadded,
    };
    for &(name, encode, decode) in KERNELS {
        check_kernel(&case, name, encode, decode);
    }
});

fn check_slice_apis(engine: &Engine, payload: &[u8], encoded: &[u8]) {
    let mut out = vec![0u8; encoded.len()];
    assert_eq!(engine.encode_slice(payload, &mut out), Ok(encoded.len()));
    assert_eq!(out, encoded);

    if !encoded.is_empty() {
        assert_eq!(
            engine.encode_slice(payload, &mut out[..encoded.len() - 1]),
            Err(Error::BufferTooSmall)
        );
    }

    let mut out = vec![0u8; engine.decoded_len_estimate(encoded.len())];
    let written = engine.decode_slice(encoded, &mut out).unwrap();
    assert_eq!(&out[..written], payload);

    // Arbitrary bytes may decode or not, but must never panic.
    let mut out = vec![0u8; engine.decoded_len_estimate(payload.len())];
    let _ = engine.decode_slice(payload, &mut out);

    // Any non-empty input needs at least 3 bytes of room, checked before decoding.
    if !payload.is_empty() {
        assert_eq!(
            engine.decode_slice(payload, &mut [0u8; 1]),
            Err(Error::BufferTooSmall)
        );
    }
}

/// Runs a raw kernel on buffers of exactly the capacity it documents, so a
/// store past it panics. Invalid input may leave garbage in the buffer, but
/// must still return.
fn check_kernel(case: &Case<'_>, name: &str, encode: RawEncode, decode: RawDecode) {
    let engine = &case.engine;

    if !case.payload.is_empty() {
        let mut out = vec![0u8; case.encoded.len()];
        if encode(engine, case.payload, &mut out).is_none() {
            return;
        }
        assert_eq!(out, case.encoded, "{name}: encode");
    }

    for input in [Some(case.encoded), case.unpadded].into_iter().flatten() {
        if input.is_empty() {
            continue;
        }
        let mut out = vec![0u8; engine.decoded_len_estimate(input.len())];
        let written = decode(engine, input, &mut out)
            .unwrap_or_else(|| panic!("{name}: unavailable after encoding"))
            .unwrap_or_else(|e| panic!("{name}: {e} on valid input"));
        assert_eq!(&out[..written], case.payload, "{name}: decode");
    }

    if !case.payload.is_empty() {
        let mut out = vec![0u8; engine.decoded_len_estimate(case.payload.len())];
        let _ = decode(engine, case.payload, &mut out);
    }
}
