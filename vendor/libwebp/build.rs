//! Builds the vendored libwebp (its decoder, encoder and sharpyuv) the same way on every target:
//! no threads, no fused multiply-add, and the inexact math functions and qsort routed to
//! one implementation in Rust (vendor/clib: slimdeer_clib.h, included ahead of every file). The
//! command line and the browser build then write the same bytes. For wasm32 vendor/clib's headers
//! stand in for a C library, and vendor/clib provides its functions.

use std::{env, fs, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let webp = root.join("libwebp");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let (wasm, x86) = (arch == "wasm32", arch == "x86_64");
    let clib = PathBuf::from(env::var("DEP_SLIMDEER_CLIB_INCLUDE").unwrap());
    let mut build = cc::Build::new();
    build.include(&webp).define("HAVE_CONFIG_H", None).define("NDEBUG", None).warnings(false);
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
    if x86 {
        build.define("SLIMDEER_FILTER_AVX2", None);
    }
    // Enable upstream CPU dispatch for lossy DSP and lossless decoding.
    // Keep lossless encoding, alpha and the other shared filters on their C paths.
    let mut dsp = Vec::new();
    let mut sse41 = Vec::new();
    let mut sources = vec![root.join("glue/slimdeer_webp.c")];
    for dir in ["src/dec", "src/dsp", "src/enc", "src/utils", "sharpyuv"] {
        for entry in fs::read_dir(webp.join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if !path.extension().is_some_and(|e| e == "c") {
                continue;
            }
            let name = path.file_stem().unwrap().to_str().unwrap();
            if !x86 {
                if !name.ends_with("_sse2") && !name.ends_with("_sse41") {
                    sources.push(path);
                }
            } else if name.ends_with("_sse41") {
                sse41.push(path);
            } else if name.ends_with("_sse2")
                || (dir == "src/dsp" && matches!(name, "enc" | "dec" | "cost" | "yuv" | "upsampling" | "lossless"))
                || name == "sharpyuv_dsp"
            {
                dsp.push(path);
            } else {
                sources.push(path);
            }
        }
    }
    if x86 {
        let mut dispatch = build.clone();
        dispatch.define("WEBP_HAVE_SSE2", None).define("WEBP_HAVE_SSE41", None);
        if dispatch.get_compiler().is_like_msvc() {
            dispatch.define("WEBP_MSC_SSE2", None).define("WEBP_MSC_SSE41", None);
        }
        dsp.sort();
        build.objects(dispatch.clone().files(dsp).compile_intermediates());
        // SSE2 is baseline on x86-64. SSE4.1 is selected by VP8GetCPUInfo.
        if !dispatch.get_compiler().is_like_msvc() {
            dispatch.flag("-msse4.1");
        }
        sse41.sort();
        build.objects(dispatch.files(sse41).compile_intermediates());
    }
    sources.sort();
    build.files(sources).compile("webp");
    println!("cargo:rerun-if-changed=libwebp");
    println!("cargo:rerun-if-changed=glue");
}
