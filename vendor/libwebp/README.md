# libwebp 1.6.0, built for slimdeer

slimdeer's WebP output (`slimdeer::compress_webp`, `src/webp.rs`) encodes and decodes with libwebp,
Google's WebP library (BSD-3-Clause with a patent grant: `libwebp/COPYING`, `libwebp/PATENTS`). This
crate builds it from source so that every target, the browser's WebAssembly included, writes the
same bytes for the same input, as slimdeer's PNG output does.

## What is here

- `libwebp/`: from the libwebp v1.6.0 release (github.com/webmproject/libwebp, tag v1.6.0; the
  tarball's SHA-256 is 93a852c2b3efafee3723efd4636de855b46f9fe1efddd607e1f42f60fc8f2136):
  `src/dec`, `src/dsp`, `src/enc`, `src/utils`, the public headers slimdeer's code includes from
  `src/webp`, `sharpyuv`, and AUTHORS, COPYING and PATENTS. The x86 sources cover SSE2 and SSE4.1
  for lossy encoding, reconstruction, upsampling, color conversion and lossless decoding. Other SIMD backends,
  mux, demux, tools and build files are omitted. The local `src/webp/config.h` documents the
  per-file build configuration.
- `src/enc/alpha_enc.c` exposes the lossless alpha filter list and each trial
  separately. The Rust caller can run trials concurrently without encoding a
  throwaway VP8 frame. It keeps the first shortest unpadded ALPH payload.
- For opaque paired encodes, `src/enc/filter_enc.c` retains the default filter
  strengths before automatic selection. `webp_enc.c` and `syntax_enc.c` write
  the two headers separately and reuse the completed token partitions.
- In `src/enc/quant_enc.c`, the intra 4×4 search skips modes when the header
  cost alone or the header cost plus reconstruction error already matches
  or exceeds the best score. The 16?16 search uses the same bound once
  flatness is settled. Equal scores keep the earlier mode. Trellis quantization
  skips duplicate initial states and all-zero paths, and uses SSE2 on x86-64
  to locate significant coefficients before scanning in zigzag order.
- The local change in `src/enc/filter_enc.c` uses `glue/filter_ssim.h` for
  filter selection. It factors the 7×7 integer kernel into two passes and
  reuses identical planes within a macroblock. It keeps the reference SSIM
  calculation and the original order of floating-point additions.
- On x86-64, Rust checks AVX2 support at runtime. When available,
  `glue/filter_ssim_avx2.h` forms the five integer moments once per pixel,
  accumulates vertically then horizontally and calculates four SSIM ratios
  at a time. The chroma windows retain their clipped weights.
  Other CPUs and WebAssembly use the scalar filter.
- `glue/slimdeer_webp.c`: entry points with plain arguments (encode, decode, free, and a source
  picture converted to YUV once), so the Rust side declares none of libwebp's structs.
- `src/lib.rs`: the Rust API (`encode_lossy`, `encode_lossless`, `encode_near_lossless`, `decode`;
  `Source`, an image converted to YUV once for any number of lossy encodes, from any number of
  threads; `Tuning`, WebPConfig's finer settings). libwebp, built without threads, sets up its
  function tables on first use without a lock, so the first call of any of these runs one encode
  and decode of each kind (`warm_up`) before any could run on several threads.
  `with_decoded_rgba` lends the decoder's output to a callback for scoring.
  The allocation is freed when the callback returns or unwinds.

The C library functions libwebp calls (below) are `vendor/clib`'s, which `vendor/mozjpeg` shares.

## How it is built (build.rs)

The same way on every target, for the same output everywhere:

1. **Runtime dispatch on x86-64.** The selected lossy DSP files and SharpYUV use libwebp's
   `VP8GetCPUInfo` checks. The SSE4.1 kernels are compiled separately. Lossless encoding and alpha
   functions retain their C paths. The filter has its own AVX2 check. Threading stays disabled.
2. **No fused multiply-add.** `-ffp-contract=off`: clang fuses `a * b + c` on targets with FMA, such
   as arm64, and a fused result can differ in the last bit.
3. **One libm and one qsort.** `vendor/clib/include/slimdeer_clib.h`, included ahead of every file,
   sends libwebp's inexact math functions (log, log2, log10, exp, pow, logf, expf) to Rust's `libm`
   crate, which gives the same bits on every target, and qsort to a stable sort (`vendor/clib`):
   system math libraries differ in the last bits, and qsort implementations order equal elements
   differently. sqrt, floor, ceil, fabs and round are exact operations and stay as they are.
4. **wasm32 has no C library.** For it, `vendor/clib/libc/` holds the few headers libwebp includes
   (declarations only; exact math functions as wasm instructions), malloc, calloc, realloc and free
   are Rust's allocator, and `vendor/clib/libc.c` has abort, getenv and abs. memcpy and friends come
   from Rust's compiler-builtins. `-ffreestanding` keeps clang from expecting more.

Checked: libwebp's output hashes the same natively (arm64) and as wasm32 (lossy at three
qualities and their decodes, lossless at three levels), and slimdeer's `tests/webp.rs` pins the
bytes of four whole compressions, which a wasm32 build reproduces and the release workflow runs on
all four release targets.
Plain C turned out to give the same files as Homebrew's cwebp 1.6.0 with its NEON code (lossy and
lossless, byte for byte on the files compared).
