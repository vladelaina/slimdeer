//! Builds the vendored libwebp (its decoder, encoder and sharpyuv) the same way on every target:
//! scalar codec, no threads, no fused multiply-add, and the inexact math functions and qsort routed to
//! one implementation in Rust (vendor/clib: slimdeer_clib.h, included ahead of every file). The
//! command line and the browser build then write the same bytes. For wasm32 vendor/clib's headers
//! stand in for a C library, and vendor/clib provides its functions.

use std::{env, fs, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let webp = root.join("libwebp");
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "wasm32";
    let clib = PathBuf::from(env::var("DEP_SLIMDEER_CLIB_INCLUDE").unwrap());
    let mut build = cc::Build::new();
    build
        .include(&webp)
        // libwebp/src/webp/config.h: no WEBP_HAVE_SSE2/NEON/..., so no SIMD code (its results can
        // differ from the plain C's), and no WEBP_USE_THREAD
        .define("HAVE_CONFIG_H", None)
        .define("NDEBUG", None)
        .warnings(false);
    // Include our math shims before every source file. MSVC uses /FI and disables
    // implicit multiply-add contraction under /fp:precise.
    let header = clib.join("slimdeer_clib.h");
    if build.get_compiler().is_like_msvc() {
        build.flag("/fp:precise").flag(format!("/FI{}", header.display()));
    } else {
        build.flag("-ffp-contract=off").flag("-include").flag(header.to_str().unwrap());
    }
    if wasm {
        build.include(env::var("DEP_SLIMDEER_CLIB_LIBC").unwrap()).flag("-ffreestanding");
    }
    // Only the integer moments of the filter search have a SIMD path.
    // Keep the baseline ISA for this crate, including its runtime dispatch.
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "x86_64" {
        build.define("SLIMDEER_FILTER_AVX2", None);
    }
    build.file(root.join("glue/slimdeer_webp.c"));
    for dir in ["src/dec", "src/dsp", "src/enc", "src/utils", "sharpyuv"] {
        let mut files: Vec<PathBuf> =
            fs::read_dir(webp.join(dir)).unwrap().map(|entry| entry.unwrap().path()).filter(|path| path.extension().is_some_and(|e| e == "c")).collect();
        files.sort();
        build.files(files);
    }
    build.compile("webp");
    println!("cargo:rerun-if-changed=libwebp");
    println!("cargo:rerun-if-changed=glue");
}
