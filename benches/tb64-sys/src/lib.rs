//! Minimal FFI shim over [Turbo-Base64](https://github.com/powturbo/Turbo-Base64), used
//! only by the `base64-turbo` benchmarks.
//!
//! The build script compiles a user-supplied checkout; without one, [`AVAILABLE`] is
//! `false` and the benchmark skips tb64.
//!
//! Calls go straight to the `_tb64e` / `_tb64d` function pointers, which upstream
//! documents as its fastest entry point, and add no checks a C caller wouldn't pay for.

#![allow(unsafe_code)]

/// Whether the C library was found and linked in.
pub const AVAILABLE: bool = cfg!(tb64);

/// Extra trailing bytes every buffer passed to [`encode`] and [`decode`] must have.
///
/// Upstream never runs its kernels on exactly sized buffers, and documents reads of up
/// to 32 bytes past the input.
pub const SLACK: usize = 64;

#[cfg(tb64)]
mod ffi {
    use core::ffi::c_char;

    /// `size_t (*)(const unsigned char *, size_t, unsigned char *)`.
    pub type Func = unsafe extern "C" fn(*const u8, usize, *mut u8) -> usize;

    #[allow(non_upper_case_globals)]
    unsafe extern "C" {
        pub static _tb64e: Func;
        pub static _tb64d: Func;

        pub fn tb64ini(id: u32, isshort: u32);
        pub fn cpuini(cpuisa: u32) -> u32;
        pub fn cpustr(cpuisa: u32) -> *mut c_char;
    }
}

/// Runs the CPU detection that installs the kernels behind `_tb64e` / `_tb64d`.
///
/// Must be called once before [`encode`] or [`decode`]; until then both are scalar.
/// `isshort` stays 0: the short-string variants skip validation, unlike every other
/// candidate.
pub fn init() {
    #[cfg(tb64)]
    // SAFETY: `tb64ini` only writes tb64's own globals. Called before any codec call.
    unsafe {
        ffi::tb64ini(0, 0);
    }
}

/// The instruction set tb64 selected, e.g. `"avx512_vbmi"` — for the benchmark report.
#[must_use]
pub fn isa() -> String {
    #[cfg(tb64)]
    // SAFETY: `cpustr` returns a pointer to a static string literal inside the library.
    let name = unsafe {
        core::ffi::CStr::from_ptr(ffi::cpustr(ffi::cpuini(0)))
            .to_string_lossy()
            .into_owned()
    };
    #[cfg(not(tb64))]
    let name = String::from("unavailable");
    name
}

/// Encodes `src` into `dst`, returning the number of bytes written.
///
/// # Safety
///
/// [`init`] must have been called, and `dst` must be at least the padded encoded length
/// plus [`SLACK`] bytes long.
#[must_use]
pub unsafe fn encode(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(tb64)]
    // SAFETY: upheld by the caller.
    let written = unsafe { (ffi::_tb64e)(src.as_ptr(), src.len(), dst.as_mut_ptr()) };
    #[cfg(not(tb64))]
    let written = unavailable(src, dst);
    written
}

/// Decodes `src` into `dst`, returning the number of bytes written, or 0 on invalid input.
///
/// # Safety
///
/// [`init`] must have been called, and `dst` must be at least `src.len() / 4 * 3 + `
/// [`SLACK`] bytes long.
#[must_use]
pub unsafe fn decode(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(tb64)]
    // SAFETY: upheld by the caller.
    let written = unsafe { (ffi::_tb64d)(src.as_ptr(), src.len(), dst.as_mut_ptr()) };
    #[cfg(not(tb64))]
    let written = unavailable(src, dst);
    written
}

#[cfg(not(tb64))]
fn unavailable(_src: &[u8], _dst: &mut [u8]) -> usize {
    panic!("tb64-sys was built without the Turbo-Base64 source; guard calls on `AVAILABLE`")
}
