# slimdeer

**Smaller images. Same picture.** slimdeer makes PNG and JPEG images smaller, or turns them into WebP and AVIF, with no quality slider: for each image it searches for the smallest file whose perceptual score still reaches a target picked for that image. A PNG becomes the palette PNG that does (palette sizes from 2 to 256 colors, with and without dithering): at the same quality, the median image comes out **8–12% smaller than with TinyPNG**, the best result of any open-source compressor we've measured. slimdeer was called pngdeer until version 0.3.0.

**[Try it in your browser →](https://heydeer.ai/open-source/slimdeer)** Nothing is uploaded: images are compressed on your device.

[![slimdeer in the browser](.github/slimdeer.png)](https://heydeer.ai/open-source/slimdeer)

```bash
brew install heydeer/tap/slimdeer
slimdeer logo.png photo.jpg    # writes logo.min.png and photo.min.jpg
```

- **Picks the quality for you**: about what TinyPNG would give the image, never above 90 on SSIMULACRA2's scale, which is indistinguishable at 1:1.
- **Same bytes everywhere**: the command line (macOS and Linux) and the browser (WebAssembly, on every core) run the same Rust code and write identical files.
- **Big images too**: up to 40 megapixels in the browser, more on the command line.
- **JPEG photos too**: re-encoded with mozjpeg at the lowest quality that keeps the target, 13% smaller in total than TinyPNG's at its quality ([details](#jpeg)).
- **AVIF too**: from PNGs and JPEG photos, 22% smaller in total than TinyPNG's AVIF at its quality ([details](#avif)).
- **Animated PNGs stay animated**: every frame on one palette and at the target quality, timing kept; 28% of the original size on 12 animated emoji, about even to 16% smaller than TinyPNG ([notes](experiments/apng/FINDINGS.md)).
- **Free and open source**: MIT.

## Leaderboard

We ran slimdeer, TinyPNG and eight open-source quantizers on 180 PNGs: icons, UI screenshots, illustrations, photos, cut-outs and 3D renders. Every output was scored against its original with [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2), a perceptual metric where 90 means indistinguishable at 1:1. TinyPNG is the yardstick:

- **Points**: median SSIMULACRA2 points above (+) or below (−) TinyPNG when a tool's file is as big as TinyPNG's.
- **Reaches**: images where a tool can match TinyPNG's quality at all.

Each cell gives the held-out set (71 images) / the tuning set (109 images):

| Compressor | Points | Reaches |
|---|---:|---:|
| **slimdeer** | **+1.7 / +2.0** | **67 / 106** |
| TinyPNG (the yardstick) | 0 | 71 / 109 |
| pngquant | 0.0 / +0.3 | 53 / 87 |
| quantizr | −0.1 / −1.0 | 39 / 53 |
| exoquant | −3.7 / −5.1 | 19 / 24 |
| NeuQuant | −6.5 / −9.8 | 4 / 5 |
| FFmpeg | −7.0 / −8.8 | 16 / 15 |
| quantette | −7.6 / −9.6 | 18 / 21 |
| ImageMagick | −11.3 / −14.5 | 3 / 8 |
| Pillow | −16.8 / −19.5 | 4 / 4 |

At TinyPNG's quality, slimdeer's files are 12% smaller on the held-out set and 8% smaller on the tuning set (median image).

- **Held out**: slimdeer's parameters were tuned on the 109 images; the other 71 were collected afterwards and never used for tuning.
- **Generous to the others**: each open-source tool gets its best of ten settings per image, picked after the fact. slimdeer's results are what you get, searched at compression time.
- **A second opinion**: scored with butteraugli instead, which the search never looks at, slimdeer's files are still 6–9% smaller than TinyPNG's at the same quality.
- TinyPNG ran through its API in October 2026. [bench/](bench/) reruns everything; the website screenshots in the sets aren't ours to share, so a rerun covers 155 of the 180 images.

### WebP

slimdeer also writes WebP (an output name ending in `.webp`, or the switch in the browser): the smaller of its palette image stored losslessly and the lowest lossy quality that keeps the target (a JPEG photo: [below](#jpeg)). Against TinyPNG's WebP on 120 of the images, the size each tool needs to match TinyPNG's quality (median image / in total), and how many images it can bring up to that quality:

| Compressor | Size at TinyPNG's quality | Reaches |
|---|---:|---:|
| **slimdeer** | **95.0% / 93.9%** | **118** |
| TinyPNG (the yardstick) | 100% | 120 |
| cwebp, best of 27 settings | 97.9% / 110.2% | 120 |
| pngquant + cwebp, best of 10 | 135.0% / 212.1% | 115 |

- **cwebp** is libwebp's own encoder, the library Squoosh, sharp and Pillow encode with. It gets its best of 27 settings per image, picked after the fact: 13 qualities with and without the auto filter, and lossless. **pngquant + cwebp** stores pngquant's palette image as lossless WebP, TinyPNG's palette route from open-source parts.
- At TinyPNG's file size, on the 40 images where all three can be compared, slimdeer scores 2.6 SSIMULACRA2 points above TinyPNG, pngquant + cwebp 1.9, cwebp −0.3.
- Out of the box, cwebp's default quality makes files 6% bigger than TinyPNG's on the median image, and slightly worse. slimdeer's automatic quality makes them 5% smaller, as good.
- WebP's settings were chosen on these 120 images. On the other 60, against a stand-in that matches TinyPNG's WebP on these (same size and score, median), slimdeer is 4% smaller. The [WebP notes](experiments/webp/FINDINGS.md) have the details.

### JPEG

slimdeer also takes JPEG photos (`slimdeer photo.jpg -o smaller.jpg`, or drop them in the browser) and writes a smaller JPEG: re-encoded with mozjpeg at the lowest quality that keeps the target, never bigger than the photo. On 60 photos from Wikimedia Commons, 30 web-size copies and 30 camera originals, the size each tool needs to match TinyPNG's quality (median photo / in total), and how many photos it can bring up to that quality:

| Compressor | Size at TinyPNG's quality | Reaches |
|---|---:|---:|
| **slimdeer** | **87.8% / 85.4%** | **60** |
| TinyPNG (the yardstick) | 100% | 60 |
| jpegli, best of 12 settings | 89.2% / 87.2% | 60 |
| mozjpeg, best of 7 qualities | 94.2% / 89.1% | 59 |

- **jpegli** is Google's JPEG encoder from the JPEG XL project, **mozjpeg** Mozilla's, which Squoosh uses. Each gets its best setting per photo, picked after the fact: qualities 40–90, jpegli also at 4:2:0. slimdeer's files are pooled the same way (its encoder, mozjpeg with its MS-SSIM-tuned table at 4:2:0, at qualities 50–85, and its own runs), as in the PNG and WebP tables. The file it writes with TinyPNG's score as the target is 89.5% / 86.7% of TinyPNG's size.
- At TinyPNG's file size, slimdeer scores 3.3 SSIMULACRA2 points above TinyPNG on the median photo, jpegli 3.1, mozjpeg 1.8.
- At its automatic quality, slimdeer's files are 82% of TinyPNG's size on the median photo (84% in total), scoring about the same (median +0.2 points). mozjpeg's default quality makes them 7% bigger than TinyPNG's, 5 points better.
- Like TinyPNG, slimdeer gives big photos a lower quality than small ones: a large photo is seen scaled down. Unlike TinyPNG, it keeps the color profile (unless sRGB) and the orientation, and drops the rest of the camera's metadata.
- **WebP from a JPEG** (`slimdeer photo.jpg -o photo.webp`, or the switch in the browser): turned upright, at the same automatic quality. At TinyPNG's WebP quality it needs 95.3% / 91.3% of TinyPNG's WebP size; cwebp, given its best of 13 settings per photo, about the same. At equal quality it is no smaller than slimdeer's own JPEG (99% on the median photo), so it is there for sites that want WebP.
- The [JPEG notes](experiments/jpeg/FINDINGS.md) have the details. TinyPNG ran through its API in October 2026.

### AVIF

slimdeer also writes AVIF (an output name ending in `.avif`, or the switch in the browser), from PNGs and JPEG photos: libaom's lowest quality that keeps the target as Chrome shows the file. On 54 images, 30 of the photos above and 24 PNGs of every kind, every file decoded by Chrome, the size each tool needs to match TinyPNG's AVIF's quality (median image / in total), and how many images it can bring up to that quality:

| Compressor | Size at TinyPNG's quality | Reaches |
|---|---:|---:|
| **slimdeer** | **77.4% / 78.1%** | **54** |
| TinyPNG (the yardstick) | 100% | 54 |
| avifenc, best of 33 settings | 89.3% / 83.3% | 54 |
| rav1e, best of 11 qualities | 102.0% / 97.3% | 54 |

- **avifenc** is libavif's encoder with libaom, what Squoosh and sharp encode with; **rav1e** the Rust encoder, through ravif. Each gets its best setting per image, picked after the fact: qualities 30–90, avifenc at its default speed in 4:4:4 at 8 and 10 bits and in 4:2:0. slimdeer's files are pooled the same way (its runs at five targets around TinyPNG's quality and its automatic one); the one it writes with TinyPNG's score as the target is 81.1% / 81.2% of TinyPNG's size, smaller and no worse on 53 of the 54.
- At TinyPNG's file size, slimdeer scores 5.7 SSIMULACRA2 points above TinyPNG on the median image, avifenc 3.5, rav1e 0.4.
- TinyPNG writes every AVIF at one fixed quantizer, so how good its files look follows the image (47 to 89 here). slimdeer's automatic quality aims at TinyPNG's on the median: 80% of TinyPNG's size on the median image (76% in total) and 0.5 points better, though better or worse image by image. avifenc's default quality makes files 32% bigger than TinyPNG's, 9 points better.
- In the browser AVIF is a build of its own, loaded only when picked (1.8 MB more, gzipped), and it writes the command line's files. On a 14-core Mac it takes about 10 s for an icon or a 1 MP photo, 40 s for a 5 MP screenshot, and under a minute for a 24 MP photo, the most it takes.
- The [AVIF notes](experiments/avif/FINDINGS.md) have the details. TinyPNG ran through its API in October 2026.

## How it works

- **Searches the palette**: palette sizes from 2 to 256 colors, each tried a few ways (with and without Floyd–Steinberg dithering, with neighbour smoothing, with a second palette builder), and the smallest file that reaches the target wins.
- **Scores what you'd see**: SSIMULACRA2, measured in-process. Colors are matched in Oklab, smooth gradients are always dithered, and transparent pixels are judged over light and dark backgrounds.
- **Stays fast on big images**: large images are searched on a downscaled preview and checked at full size.

The [research notes](experiments/palette-feedback/FINDINGS.md) follow every step, from the first comparison with TinyPNG to today's defaults.

## Command line

```bash
slimdeer photo.jpg                 # photo.min.jpg, at a quality picked for it
slimdeer *.png -d dist             # dist/NAME.png for each
slimdeer -r assets -d dist         # PNG, JPEG and still WebP files under assets, into the same folders under dist
slimdeer --device gpu -v shot.webp # shot.min.webp, with GPU processing and per-file timing
slimdeer -r photos -d dist --format webp  # convert a folder to WebP
slimdeer logo.png --format webp    # logo.min.webp (also avif; from a PNG or a JPEG)
slimdeer in.png -o out.avif        # out.avif, the format as its name says
slimdeer shot.png --target 90      # a fixed SSIMULACRA2 score: 90 looks lossless, 70 is high quality
slimdeer - < in.png > out.png      # stdin to stdout
slimdeer --help
```

The CLI stays quiet on success. Use `-v` for sizes and per-file times or `--json` for a JSON report per file. A file that fails doesn't stop the others (slimdeer then exits 1). A name it makes up never replaces an input. An explicit `-o` can. With `-r`, a folder stands for the PNG, JPEG and WebP files in it and every folder below it. Hidden files and folders, linked folders, earlier `NAME.min.EXT` outputs and a `-d` folder inside it are left out. Two inputs that would get the same output name are reported and kept separate.

Still WebP inputs stay WebP. The search compares a palette version and lossy WebP against the decoded original, preserving any ICC profile. It keeps the original bytes if the candidate is larger or falls short of the quality target. Animated WebP input is unsupported.

WebP compression always uses the optimized search. PNG and still WebP inputs retain the palette comparison. Older scripts can still pass `--webp-fast` with no effect. Rust callers should remove the former `WebpOptions::fast` field from their settings.

For images up to one megapixel at the default preview setting, the encoder can reuse source scoring data and palettes if the automatic target changes. The original and the preview have separate caches. Each pass ranks and verifies its own candidates. The encoder can also prepare lossless WebP while optimizing the palette PNG, reusing the result only when its decoded pixels match the final PNG. These optimizations can increase peak memory use.

With the default build, consecutive still PNGs, JPEGs and still WebPs can run in groups of up to three. Each input must be at most one megapixel and 12 MiB. Groups of still WebPs above the preview size can split the Rayon worker budget across per-file pools. If there are too few workers or a pool cannot start, the group uses the shared pool. Parallel processing can raise peak memory use. Writes and reports stay in input order. Each file's time includes waiting for the group. For throughput, divide elapsed time for the command by the number of images.

From source: `cargo build --release`, and the binary is `target/release/slimdeer`.

### Local desktop interface

Build with `cargo build --locked --release -p slimdeer-desktop`, then run
`target/release/slimdeer-desktop.exe` on Windows or `target/release/slimdeer-desktop`
on macOS and Linux. The executable embeds the folder interface. It starts a
loopback server on a temporary port and opens the default browser. Keep the
terminal open while working, then press Ctrl+C to stop the server. Use
`--no-open` to print the address without launching a browser.

Drop images, folders or ZIPs into the page. The browser handles archives, previews
and downloads. Each image goes to the local Rust engine in memory, up to 128 MiB
per request. The page selects OpenCL when available and displays the device
name. Turn off OpenCL to reprocess the same originals on the CPU. A GPU error
triggers a CPU retry if memory permits. The preview identifies the fallback. Stopping a batch
discards its results and stops dispatching work. Native calls already in progress
can finish in the background.

The desktop page dispatches up to six images over the browser's local HTTP/1.1
connections. The parallel image selector can lower this limit. All images share
the Rayon CPU pool, including when processing a single image. The scheduler
reserves memory by pixel count. Images over 8 megapixels and animated PNGs
take an exclusive lock shared by desktop instances using the same temporary
directory. The lock file contains no image data. Windows checks available
commit space as well as RAM before starting a job and can fall back to CPU
or flag the image for retry if the job would leave too little memory.
The reported peak counts overlapping native image jobs across the local server.

JPEG and lossy WebP searches test up to three quality settings per round.
When scoring in order, the first setting that reaches the target rules out
higher settings in that round. The search continues at lower settings if
needed. The `tries` count excludes encodes discarded before scoring. On the
GPU path, JPEGs over 8 megapixels can encode several settings on CPU threads
while keeping only one decoded candidate at a time for scoring. WebP scores
directly from the decoder's buffer.

Still PNG searches can reuse source colors, edge strengths and dithering
masks across palettes on grids of up to four megapixels, including images
with transparency. Each preview and full-size image has its own data.

Stills over 40 megapixels retain their original resolution. Large
OpenCL jobs reuse temporary buffers across color channels. On CPU and in the
standalone HTML, images over 40 megapixels use overlapping strips for quality
scoring, which can cause small score differences at strip boundaries. The
quality target stays the same. WebP encoding supports up to 16,383 pixels per
side. For a larger side keep the original format. The scoring engine supports
up to 268,435,456 pixels including any minimum-size padding. Available memory
can impose a lower practical limit, particularly in WebAssembly.

Failed encodes appear in a separate list. Retry one file or queue all failed
files. For more than five failures, search by filename or directory to retry
only the matches. Retries run one at a time after the current pass and keep
the successful files, including their names and any collision suffixes.
Download the ZIP again after a successful retry to include the recovered
files. Files that could not be read from a folder or ZIP need to be imported again.

For the current selection the page compares possible duplicates byte by byte
and keeps up to 64 MiB of recent outputs for switching back to earlier settings.
Changing hardware or parallelism, clearing the selection or importing a new
batch clears this cache. Nothing is saved to a server or browser storage.

The folder interface source lives in `web/src/folder.html`. The standalone
`web/pkg/folder.html` generated by `web/build.sh` uses WebAssembly.
Its workers read JPEG, PNG and WebP dimensions from the first 64 KiB when
possible. They fall back to browser decoding for incomplete headers or formats
that require rasterization. Both interfaces verify the CRC32 of every image
read from a ZIP and compute output checksums in the workers.
The native executable requires no WebAssembly build. With Chrome and
`playwright-core` installed, run `node web/check-folder.cjs` to test the
standalone page or append the running desktop URL to test the native app.

For a local Windows GNU build on a CPU with AVX2 and FMA, set
`$env:RUSTFLAGS = "-C target-feature=+fma,+avx2"` in PowerShell before building
and running the GPU tests. This enables hardware fused multiply-add for the
CPU reference. The default GNU runtime can round the product separately and
produce small score differences. Only use this build on compatible processors.

### GPU processing

Native builds default to `--device cpu`. Use `--device gpu` to run SSIMULACRA2 scoring and large opaque k-means assignments on an OpenCL GPU. For opaque stills of 100,000 to 1,000,000 pixels with 16,384 to 262,144 colors, the GPU can also build the histogram and identify edges and smooth gradients. Above 350,000 pixels it can accumulate palette feedback when the totals fit exactly. At zero requested dithering, smooth gradients still receive error diffusion. The GPU supplies nearby colors and distance bounds so the CPU can keep the original diffusion order and resolve ambiguous choices. These extra steps fall back to the host if unavailable. Encoding and decoding run on the CPU. The feature also works with `--score`. Library users can set `Settings::device` to `slimdeer::Device::Gpu`.

The default native build includes the `gpu` feature and loads OpenCL only on request. The driver must support OpenCL 1.2, double precision and correctly rounded single-precision division. Dedicated GPUs take priority. On dedicated GPUs with at least 4 GiB of memory, parallel builds can use up to three queues each for scoring and color assignment. This uses extra device memory. If additional queues cannot start, the remaining queues handle the work. If initialization fails, the command reports the error. The browser stays on the CPU.

Queues share immutable color tables and reuse a bounded set of device buffers. Slimdeer caches compiled OpenCL programs in the user's cache directory (`%LOCALAPPDATA%\slimdeer\opencl` on Windows, `~/Library/Caches/slimdeer/opencl` on macOS, or `$XDG_CACHE_HOME/slimdeer/opencl` with a default of `~/.cache/slimdeer/opencl` on Linux). The cache contains no image data. Changing the driver, device, kernel source or build options selects a new entry. If the cache is unavailable, Slimdeer compiles from source.

Use `-v` to see the selected GPU and its initialization time. File timings include reads and writes and exclude the one-time OpenCL initialization, which can outweigh the savings on a single image. Pass multiple files in one invocation to share that cost. GPU reductions can differ slightly in the last digits of a score, which can affect close decisions. Run `cargo test --release --test gpu -- --ignored` on a supported machine to compare both modes.

To compare two builds on the same still WebPs, run `python bench/webp_devices.py OLD_EXE NEW_EXE SOURCE_DIR NEW_RESULTS_DIR`. Use `--old-fast` for older builds that required an explicit flag. The script checks repeatability for each build and device, including output hashes and report fields other than timings and output paths. It saves per-trial reports and median times including process startup. It runs one warm-up batch per configuration, five single-image trials per file and three timed batches. Use `--batch-trials 12` for a longer comparison with alternating run order.

## Browser

The [web app](web/) runs the same code compiled to WebAssembly. Its threaded build uses the same group limits for small PNGs. To run it locally ([web/build.sh](web/build.sh) lists the toolchain it needs):

```bash
sh web/build.sh
python3 web/serve.py   # http://localhost:8770
```

## License

[MIT](LICENSE). Dependencies keep their own licenses ([web/THIRD_PARTY_LICENSES.txt](web/THIRD_PARTY_LICENSES.txt)), as do the test and sample images (the `SOURCES.md` next to them). JPEG output is encoded with [mozjpeg](vendor/mozjpeg): this software is based in part on the work of the Independent JPEG Group. AVIF output is encoded with [libaom](vendor/libaom).
