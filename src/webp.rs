//! WebP output: per image, the smaller of two WebP files that keep a quality target.
//!
//! The target is `--target`'s, or automatically TinyPNG's WebP quality for the image (round 3 of
//! experiments/webp/FINDINGS.md). TinyPNG's WebP is its palette PNG stored losslessly, or where that
//! is bigger, libwebp at about quality 70: so slimdeer's PNG (whose automatic target is TinyPNG's PNG
//! quality) is compared with a lossy file at quality 70 (WebpOptions::reference_quality, libwebp's
//! default settings), and where that is smaller, its score becomes the target (at most 90, as for
//! PNG) and the PNG search runs again for it where its palette might win (PALETTE_REACH).
//!
//! On bounded images the searches share scoring data and palettes.
//!
//! - Lossless: the PNG's own pixels (the palette image, or the source where the PNG kept it) as
//!   lossless WebP. Same pixels, same score; libwebp's palette coding beats oxipng's PNG by 2–31%.
//! - Lossy: the lowest libwebp quality (0–100) whose file scores at least the target, as the
//!   search scores, at libwebp's slowest method with sharp YUV and its auto filter (round 4), or
//!   the quality-70 file where that is smaller. It wins big on photos, cut-outs, 3D renders and 2×
//!   screenshots, and loses on flat icons and 1× UI, where it can need more than twice the bytes or
//!   never get there.
//!
//! Colors: WebP carries color information only as an ICC profile. An iCCP chunk becomes the file's
//! ICCP, an image in sRGB needs none, and the rest (cICP, or gAMA and cHRM that aren't sRGB's) is
//! refused rather than shown in the wrong colors. Animated PNGs are refused too.
//!
//! A JPEG photo (with the jpeg feature) has only the lossy candidate: its pixels don't fit a
//! palette. It is decoded as for JPEG output (jpeg.rs) and turned as its EXIF orientation says,
//! since browsers don't turn a WebP file; its ICC profile is kept unless it is sRGB's, the rest of
//! its metadata dropped. Automatic quality is JPEG output's (jpeg::auto_target). The file is WebP
//! even where it is bigger than the JPEG, since WebP is what was asked for.

mod early;
mod lossless;
mod schedule;
use early::Early;
use lossless::Lossless;
use rgb::{ComponentBytes, FromSlice};

use crate::codec::{self, Error};
use crate::par;
use crate::quality::{self, Found, Tried};
use crate::search::{Scorer, WebpSearch, AUTO_CAP};
use crate::{Compressed, Settings, WebpOptions, RGBA};

/// The first guess at the quality that reaches the target, without a reference to go by: targets
/// from TinyPNG's PNG quality mostly land between 80 and 95.
const FIRST_QUALITY: f64 = 90.0;
/// The same for a JPEG photo at its automatic target.
#[cfg(feature = "jpeg")]
const FIRST_PHOTO_QUALITY: f64 = 70.0;
/// About how many points a lossy file's score gains per quality step there, to aim from the one
/// side of the target known so far.
const SLOPE: f64 = 0.5;
/// Above this many pixels the PNG searches and the lossy work take turns rather than run alongside,
/// for memory: wasm32 has 4 GB, and each one's scoring holds much of it at these sizes.
const PARALLEL_PIXELS: usize = 8_000_000;
/// Lossless levels (cwebp -z) every image gets, the smaller file kept: on the benchmark each wins
/// about half the time, and between them they come within 1.6% of level 9 on the median image (3%
/// in total), which takes about 20 times as long: 15 s on a 5 MP screenshot.
const FAST_LEVELS: [u8; 2] = [3, 6];
/// Automatic quality: the PNG search runs again at the reference's score only where the palette
/// might win there, its lossless file at the PNG's target at most this many times the reference
/// lossy file. On the benchmark it won up to 2.5 times (16 of 113 images, 5–44% smaller than lossy
/// WebP), and the search costs as much again as the first.
const PALETTE_REACH: f64 = 3.0;
/// What a slow level (WebpOptions::slow_lossless_level) saves at most over FAST_LEVELS' best,
/// about: it runs only where the lossy file isn't smaller by more than this.
const SLOW_GAIN: f64 = 0.10;

pub struct CompressedWebp {
    pub webp: Vec<u8>,
    /// The score the file had to reach (see the module).
    pub target: f64,
    /// The PNG whose pixels made the lossless candidate (`compress`'s, at `target` where the PNG
    /// search ran for it). None for JPEG.
    pub png: Option<Compressed>,
    /// "lossy", "lossless" or "original" for a WebP input kept unchanged.
    pub mode: &'static str,
    /// The lossy file's quality (also when the lossless one won): the lowest that reaches the
    /// target, or where none does, the best-scoring one tried.
    pub quality: Option<u32>,
    pub score: f64,
    pub lossless_bytes: Option<usize>,
    /// The level of the lossless candidate kept.
    pub lossless_level: Option<u8>,
    pub lossy_bytes: Option<usize>,
    /// Lossy candidates scored in the search, excluding unused encodes.
    pub tries: usize,
    pub rounds: usize,
    /// Automatic quality: the reference lossy file's quality, score and size, and the lossless
    /// file's size at the PNG's target it was weighed against. None without a comparison.
    pub reference: Option<(u32, f64, usize, usize)>,
    pub profile: Profile,
}

/// Where the time went, in milliseconds (zeros when Settings::clock is None). The lossy search runs
/// alongside the PNG search for the reference's target, when there is one: `lossy` is them both.
/// On small images the reference probe can overlap the initial PNG search.
/// For a JPEG, `png` is decoding it.
#[derive(Default)]
pub struct Profile {
    pub png: f64,
    pub lossless: f64,
    pub reference: f64,
    pub lossy: f64,
}

impl CompressedWebp {
    pub fn json(&self) -> String {
        let or_null = |v: Option<String>| v.unwrap_or_else(|| "null".into());
        let p = &self.profile;
        format!(
            r#"{{"format": "webp", "target": {:.2}, "mode": "{}", "quality": {}, "score": {:.3}, "tries": {}, "rounds": {}, "lossless_bytes": {}, "lossless_level": {}, "lossy_bytes": {}, "reference": {}, "ms": {{"png": {:.0}, "lossless": {:.0}, "reference": {:.0}, "lossy": {:.0}}}, "png": {}, "bytes": {}}}"#,
            self.target,
            self.mode,
            or_null(self.quality.map(|q| q.to_string())),
            self.score,
            self.tries,
            self.rounds,
            or_null(self.lossless_bytes.map(|b| b.to_string())),
            or_null(self.lossless_level.map(|l| l.to_string())),
            or_null(self.lossy_bytes.map(|b| b.to_string())),
            or_null(self.reference.map(|(q, s, b, l)| format!(r#"{{"quality": {q}, "score": {s:.3}, "bytes": {b}, "lossless_bytes": {l}}}"#))),
            p.png,
            p.lossless,
            p.reference,
            p.lossy,
            or_null(self.png.as_ref().map(Compressed::json)),
            self.webp.len()
        )
    }
}

pub fn is_webp(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP")
}

/// Compresses one PNG or still WebP file to WebP: `compress` first, for a target and its pixels (twice where the
/// automatic target moves, see the module), then the lossless and lossy candidates; the smaller one
/// that reaches the target wins. A JPEG (with the jpeg feature) becomes lossy WebP (`photo_webp`).
pub fn compress_webp(input: &[u8], settings: &Settings) -> Result<CompressedWebp, Error> {
    #[cfg(feature = "jpeg")]
    if crate::jpeg::is_jpeg(input) {
        return photo_webp(input, settings);
    }
    let webp_input = is_webp(input);
    let (icc, bitmap) = if webp_input {
        if riff_chunks(input).any(|(kind, data)| &kind == b"ANIM" || (&kind == b"VP8X" && data.first().is_some_and(|b| b & 2 != 0))) {
            return Err("animated WebP input is unsupported".into());
        }
        let icc = riff_chunks(input).find(|(k, _)| k == b"ICCP").map(|(_, data)| data.to_vec());
        (icc, decode(input)?)
    } else {
        (icc_profile(input)?, codec::decode(input)?)
    };
    let (w, h) = (bitmap.width, bitmap.height);
    let tick = || settings.clock.map_or(0.0, |c| c());
    let options = settings.webp;
    let mut profile = Profile::default();
    let t = tick();
    // The same full-resolution reference serves both PNG targets and the lossy search.
    let mut search = WebpSearch::new((!webp_input).then_some(input), &bitmap, settings)?;
    let shared = search.scorer();
    let reference_quality = options.reference_quality.filter(|_| settings.target.is_none());
    let early = cfg!(feature = "parallel") && (shared.is_some() || w * h <= par::WORKING_PIXELS);
    let alpha_effort = if w * h > PARALLEL_PIXELS { options.large_alpha_effort } else { options.method };
    let png_search = || search.compress_ahead(settings, Lossless::prepare).map_err(|e| e.to_string());
    let lossy_source = || -> Result<_, String> {
        let lossies = Lossies::new(&bitmap.pixels, w, h, settings, alpha_effort, shared).map_err(|e| e.to_string())?;
        let ahead = if early { Early::prepare(&lossies, reference_quality, tick) } else { Early::default() };
        Ok((lossies, ahead))
    };
    let (png, lossies) = schedule::initial(w * h, settings.device, png_search, lossy_source);
    let (mut png, prepared) = png?;
    let (lossies, Early { probe, probe_ms, rounds }) = lossies?;
    profile.png = tick() - t;
    let t = tick();
    let mut lossless = Lossless::of(&png, prepared)?;
    profile.lossless = tick() - t;

    let t = tick();
    let mut known = Vec::new();
    let (mut reference, mut estimate) = (None, FIRST_QUALITY);
    let mut target = png.report.target;
    let (mut fallback, mut again) = (None, false);
    if let Some(quality) = reference_quality {
        // TinyPNG's file: libwebp's own settings, whatever the search's
        let probe = if let Some(result) = probe {
            profile.reference = probe_ms;
            result?
        } else {
            lossies.probe(quality)?
        };
        let size = lossless.file.len();
        reference = Some((probe.quality, probe.score, probe.size, size));
        if probe.size < size {
            // TinyPNG would ship the lossy file: its quality is the target, for a palette too
            target = probe.score.min(AUTO_CAP);
            again = size as f64 <= probe.size as f64 * PALETTE_REACH;
        }
        // the search starts there, from this very file if its settings are the search's, and
        // otherwise keeps it in reserve: the search's settings don't win on every image
        estimate = probe.quality as f64;
        if probe.tuning == tuning(&options) {
            known.push(probe);
        } else if probe.score >= target {
            fallback = Some(probe);
        }
    }
    profile.reference += tick() - t;

    let t = tick();
    // where the palette misses the target, no size can rule lossy out; the palette made again for
    // a lower target (alongside) is smaller still, so this one's size bounds the search safely
    let limit = if lossless.score >= target { lossless.file.len() } else { usize::MAX };
    let mut png_search = || {
        again
            .then(|| {
                let options = Settings { target: Some(target), ..settings.clone() };
                search.compress_ahead(&options, Lossless::prepare).map_err(|e| e.to_string())
            })
            .transpose()
    };
    let lossy_search = || lossies.search(target, limit, estimate, known, rounds).map_err(|e| e.to_string());
    let (png_again, found) = if w * h <= PARALLEL_PIXELS { par::join(png_search, lossy_search) } else { (png_search(), lossy_search()) };
    drop(search);
    let found = found?;
    if let Some((second, prepared)) = png_again? {
        png = second;
        lossless = Lossless::of(&png, prepared)?;
    }
    // the lossless file falls short where the PNG search missed the target (or ran for a higher
    // one); if no lossy file reaches it either, the closest one does better than the palette
    let lossy = found.best.or(found.closest.filter(|c| lossless.score < target && c.score > lossless.score));
    // the alpha plane is the same in both, so their VP8 data decides
    let lossy = match (lossy, fallback) {
        (Some(l), Some(f)) if f.vp8_size() < l.vp8_size() || l.score < target => Some(f),
        (None, f) => f,
        (l, _) => l,
    };
    let lossy = lossy.map(|l| lossies.finished(l));
    profile.lossy += tick() - t;

    if let Some(level) = options.slow_lossless_level {
        let t = tick();
        if lossy.as_ref().is_none_or(|l| l.file.len() as f64 > lossless.file.len() as f64 * (1.0 - SLOW_GAIN)) {
            lossless.try_level(&png, w, h, level)?;
        }
        profile.lossless += tick() - t;
    }

    let quality = lossy.as_ref().map(|l| l.quality);
    let lossy_bytes = lossy.as_ref().map(|l| l.file.len());
    let lossless_bytes = Some(lossless.file.len());
    let lossless_level = Some(lossless.level);
    let (file, mode, score) = match lossy {
        Some(l) if l.file.len() < lossless.file.len() || lossless.score < target => (l.file, "lossy", l.score),
        _ => (lossless.file, "lossless", lossless.score),
    };
    let webp = match icc {
        Some(icc) => with_icc(&file, &icc, w, h),
        None => file,
    };
    let (webp, mode, score) =
        if webp_input && (webp.len() >= input.len() || score < target) { (input.to_vec(), "original", 100.0) } else { (webp, mode, score) };
    Ok(CompressedWebp {
        webp,
        target,
        png: Some(png),
        mode,
        quality,
        score,
        lossless_bytes,
        lossless_level,
        lossy_bytes,
        tries: found.tries,
        rounds: found.rounds,
        reference,
        profile,
    })
}

/// A JPEG photo as lossy WebP: the lowest quality whose file, as shown, scores at least the target
/// against the photo as shown (see the module).
#[cfg(feature = "jpeg")]
fn photo_webp(input: &[u8], settings: &Settings) -> Result<CompressedWebp, Error> {
    let tick = || settings.clock.map_or(0.0, |c| c());
    let options = settings.webp;
    let mut profile = Profile::default();
    let t = tick();
    let photo = crate::jpeg::decode(input)?;
    let (pixels, w, h) = crate::jpeg::oriented(photo.pixels, photo.width, photo.height, photo.orientation);
    let icc = photo.icc.filter(|icc| !crate::jpeg::is_srgb(icc));
    let lossies = Lossies::new(&pixels, w, h, settings, options.method, None)?;
    drop(pixels);
    profile.png = tick() - t;

    let t = tick();
    let target = settings.target.unwrap_or_else(|| crate::jpeg::auto_target(w, h));
    let found = lossies.search(target, usize::MAX, FIRST_PHOTO_QUALITY, Vec::new(), early::Rounds::default())?;
    let lossy = found.best.or(found.closest).ok_or("no WebP quality to try")?;
    profile.lossy = tick() - t;
    let lossy_bytes = Some(lossy.file.len());
    let webp = match icc {
        Some(icc) => with_icc(&lossy.file, &icc, w, h),
        None => lossy.file,
    };
    Ok(CompressedWebp {
        target,
        png: None,
        mode: "lossy",
        quality: Some(lossy.quality),
        score: lossy.score,
        lossless_bytes: None,
        lossless_level: None,
        lossy_bytes,
        webp,
        tries: found.tries,
        rounds: found.rounds,
        reference: None,
        profile,
    })
}

/// A WebP file as RGBA, decoded as browsers decode it.
pub fn decode(webp: &[u8]) -> Result<codec::Bitmap, Error> {
    let image = libwebp::decode(webp)?;
    let bytes = image.rgba;
    let pixels = if bytes.len().is_multiple_of(4) && bytes.capacity().is_multiple_of(4) {
        const { assert!(size_of::<RGBA>() == 4 && align_of::<RGBA>() == 1) };
        let (ptr, len, capacity) = bytes.into_raw_parts();
        // SAFETY: RGBA8 is four consecutive u8 fields in RGBA order. Every bit
        // pattern is valid and the allocation's byte size and alignment stay identical.
        unsafe { Vec::from_raw_parts(ptr.cast::<RGBA>(), len / 4, capacity / 4) }
    } else {
        bytes.as_rgba().to_vec()
    };
    Ok(codec::Bitmap { pixels, width: image.width, height: image.height })
}

/// A lossy file, scored.
struct Lossy {
    quality: u32,
    file: Vec<u8>,
    score: f64,
    /// The file stores its alpha plane uncompressed (a search candidate, see `Lossies`).
    raw_alpha: bool,
    /// The file's size as it ships, with the alpha plane compressed.
    size: usize,
    /// The finer settings it was encoded with.
    tuning: libwebp::Tuning,
}

impl Lossy {
    /// The file's size without its alpha plane, compressed or not.
    fn vp8_size(&self) -> usize {
        self.file.len() - chunk_size(&self.file, b"ALPH")
    }
}

/// The search's finer lossy settings.
fn tuning(options: &WebpOptions) -> libwebp::Tuning {
    libwebp::Tuning { autofilter: options.autofilter.then_some(true), ..Default::default() }
}

/// Lossy files of one image, with its YUV converted once, and scored as the PNG search scores.
///
/// With translucent pixels, candidates store their alpha plane uncompressed: compressing it is much of
/// an encode's work (at method 6 libwebp searches as hard as cwebp -z 9 does a whole file), and the
/// compressed plane is the same at every quality and setting (it depends on the alpha values and
/// alpha settings alone; the VP8 data doesn't depend on it either). So it is compressed once
/// (`alpha`; at the lossy method, or WebpOptions::large_alpha_effort over PARALLEL_PIXELS), counted
/// in each candidate's size, and put in the file that ships (`finished`): libwebp's own file where
/// the effort is the method.
struct Lossies {
    source: libwebp::Source,
    scorer: Scorer,
    raw_alpha: bool,
    /// The compressed alpha plane: an ALPH chunk, header included (None without translucency).
    alpha: Option<Vec<u8>>,
    options: WebpOptions,
}

impl Lossies {
    fn probe(&self, quality: u8) -> Result<Lossy, Error> {
        Ok(self.tries(&[quality as u32], libwebp::Tuning::default())?.remove(0))
    }

    fn new(pixels: &[RGBA], w: usize, h: usize, settings: &Settings, alpha_effort: u8, scorer: Option<Scorer>) -> Result<Self, Error> {
        let options = settings.webp;
        let convert = || libwebp::Source::new(pixels.as_bytes(), w, h, options.sharp_yuv);
        let (source, scorer) = match scorer {
            Some(scorer) => (convert()?, scorer),
            None if cfg!(feature = "parallel") && w * h <= par::WORKING_PIXELS => {
                let (source, reference) = par::join(convert, || Scorer::on_device(pixels, w, h, settings.device).map_err(|e| e.to_string()));
                (source?, reference?)
            }
            None => (convert()?, Scorer::on_device(pixels, w, h, settings.device)?),
        };
        let raw_alpha = pixels.iter().any(|p| p.a < 255);
        let mut lossies = Lossies { source, scorer, raw_alpha, alpha: None, options };
        if raw_alpha {
            let filters = lossies.source.alpha_filters(options.alpha_filtering, alpha_effort);
            let trial = |&filter: &u8| lossies.source.alpha_trial(filter, alpha_effort);
            let trials = if w * h <= par::WORKING_PIXELS && filters.len() > 1 { par::map(&filters, trial) } else { filters.iter().map(trial).collect() };
            // Compare unpadded payload sizes. Keep the first filter on ties.
            let best = trials.into_iter().collect::<Option<Vec<_>>>().and_then(|v| v.into_iter().min_by_key(Vec::len));
            lossies.alpha = if let Some(payload) = best {
                Some(chunk(b"ALPH", &payload))
            } else {
                // A failed filter must never silently change the winning file.
                let settings = libwebp::Lossy { method: alpha_effort, ..lossies.settings(FIRST_QUALITY as u32, libwebp::Tuning::default(), true) };
                let file = lossies.source.encode(&settings)?;
                let alpha = riff_chunks(&file).find(|(k, _)| k == b"ALPH");
                alpha.map(|(kind, data)| chunk(&kind, data))
            };
        }
        Ok(lossies)
    }

    fn settings(&self, quality: u32, tuning: libwebp::Tuning, alpha_compression: bool) -> libwebp::Lossy {
        let o = &self.options;
        libwebp::Lossy {
            quality: quality as f32,
            method: o.method,
            sharp_yuv: o.sharp_yuv,
            alpha_quality: 100,
            alpha_filtering: o.alpha_filtering,
            alpha_compression,
            tuning,
        }
    }

    fn evaluate(&self, quality: u32, file: Vec<u8>, tuning: libwebp::Tuning) -> Result<Lossy, Error> {
        let score = libwebp::with_decoded_rgba(&file, |rgba, _, _| {
            let pixels = rgba.as_rgba();
            if self.raw_alpha {
                self.scorer.score(pixels)
            } else {
                self.scorer.score_opaque(pixels)
            }
        })??;
        let size = file.len() - if self.raw_alpha { chunk_size(&file, b"ALPH") } else { 0 } + self.alpha.as_ref().map_or(0, Vec::len);
        Ok(Lossy { quality, file, score, raw_alpha: self.raw_alpha, size, tuning })
    }

    /// Speculative rounds need all scores because the target can still change.
    fn tries(&self, qualities: &[u32], tuning: libwebp::Tuning) -> Result<Vec<Lossy>, Error> {
        self.round(qualities, tuning, None)
    }

    /// Small candidates can be decoded and scored as soon as each finishes.
    /// For larger images keep only one scoring workspace live at a time.
    fn round(&self, qualities: &[u32], tuning: libwebp::Tuning, target: Option<f64>) -> Result<Vec<Lossy>, Error> {
        let encode = |&q: &u32| self.source.encode(&self.settings(q, tuning, !self.raw_alpha));
        if !par::can_overlap() {
            if let Some(target) = target {
                return quality::until_hit(target, qualities.iter().map(|q| self.evaluate(*q, encode(q)?, tuning)));
            }
        } else if qualities.len() > 1 && self.scorer.scored_pixels() <= par::WORKING_PIXELS && target.is_none() {
            let candidates = par::map(qualities, |q| -> Result<_, String> {
                let file = encode(q).map_err(|e| e.to_string())?;
                self.evaluate(*q, file, tuning).map_err(|e| e.to_string())
            });
            return Ok(candidates.into_iter().collect::<Result<_, _>>()?);
        } else if qualities.len() > 1 && self.scorer.scored_pixels() <= par::WORKING_PIXELS {
            // Encodes remain parallel. Decoding and scoring stop at the first
            // quality that reaches the target.
            let files = par::map(qualities, encode);
            return Ok(quality::until_hit(target.unwrap(), qualities.iter().zip(files).map(|(&q, file)| self.evaluate(q, file?, tuning)))?);
        }
        let files = par::map(qualities, encode);
        let trials = qualities.iter().zip(files).map(|(&q, file)| self.evaluate(q, file?, tuning));
        match target {
            Some(target) => quality::until_hit(target, trials),
            None => trials.collect(),
        }
    }

    /// A search candidate as it ships: its alpha plane, if any, compressed (`alpha` in place of the
    /// uncompressed one). The VP8 data, and so the decoded image and its score, are the same.
    fn finished(&self, lossy: Lossy) -> Lossy {
        let (true, Some(alpha)) = (lossy.raw_alpha, &self.alpha) else { return lossy };
        let mut file = lossy.file[..12].to_vec();
        for (kind, data) in riff_chunks(&lossy.file) {
            if &kind == b"ALPH" {
                file.extend_from_slice(alpha);
            } else {
                file.extend(chunk(&kind, data));
            }
        }
        let riff = (file.len() - 8) as u32;
        file[4..8].copy_from_slice(&riff.to_le_bytes());
        Lossy { size: file.len(), file, raw_alpha: false, ..lossy }
    }

    /// The lowest quality whose file scores at least `target` (quality::search), aiming first at
    /// `estimate`; `known` files count as tried, and a file that falls short and is already `limit`
    /// bytes ends it.
    fn search(&self, target: f64, limit: usize, estimate: f64, known: Vec<Lossy>, mut rounds: early::Rounds) -> Result<Found<Lossy>, Error> {
        quality::search(target, limit, estimate, SLOPE, known, |qualities| {
            if let Some(result) = rounds.take_matching(qualities) {
                return result.map_err(Into::into);
            }
            self.round(qualities, tuning(&self.options), Some(target))
        })
    }
}

impl Tried for Lossy {
    fn quality(&self) -> u32 {
        self.quality
    }
    fn score(&self) -> f64 {
        self.score
    }
    fn size(&self) -> usize {
        self.size
    }
}

/// A RIFF chunk: type, size, contents and a pad byte to an even size.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + data.len());
    out.extend_from_slice(kind);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
    out
}

/// The size of a WebP file's chunk of this kind, header and padding included (0 if it has none).
fn chunk_size(webp: &[u8], kind: &[u8; 4]) -> usize {
    riff_chunks(webp).find(|(k, _)| k == kind).map_or(0, |(_, data)| 8 + data.len() + data.len() % 2)
}

/// The chunks of a WebP file (after "RIFF", the size and "WEBP"): type and contents.
fn riff_chunks(webp: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut rest = webp.get(12..).unwrap_or_default();
    std::iter::from_fn(move || {
        let kind: [u8; 4] = rest.get(..4)?.try_into().unwrap();
        let len = u32::from_le_bytes(rest.get(4..8)?.try_into().unwrap()) as usize;
        let end = len.checked_add(8)?;
        let data = rest.get(8..end)?;
        rest = rest.get(end.checked_add(len % 2)?..).unwrap_or_default();
        Some((kind, data))
    })
}

/// The ICC profile a WebP version of this PNG needs to show the same colors: None for one in sRGB.
fn icc_profile(png: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    if codec::chunks(png.get(8..).unwrap_or_default()).take_while(|(kind, _)| kind != b"IDAT").any(|(kind, _)| &kind == b"acTL") {
        return Err("animated PNGs can't be written as WebP yet".into());
    }
    let color = codec::color_chunks(png);
    let kinds: Vec<[u8; 4]> = codec::chunks(&color).map(|(kind, _)| kind).collect();
    if kinds.is_empty() {
        return Ok(None);
    }
    // cICP takes precedence over iCCP, as iCCP does over gAMA and cHRM
    if kinds.contains(b"cICP") {
        return Err("this PNG's color space is set by cICP, which WebP can't carry; keep it as PNG".into());
    }
    let Some((_, iccp)) = codec::chunks(&color).find(|(kind, _)| kind == b"iCCP") else {
        let names: Vec<String> = kinds.iter().map(|k| String::from_utf8_lossy(k).into_owned()).collect();
        return Err(format!("this PNG's color space is set by {} without an ICC profile, which WebP can't carry; keep it as PNG", names.join(" and ")).into());
    };
    // a profile name, a zero, the compression method (0, zlib), then the zlib stream
    let name = iccp.iter().position(|&b| b == 0).ok_or("bad iCCP chunk")?;
    let compressed = iccp.get(name + 2..).ok_or("bad iCCP chunk")?;
    let icc = miniz_oxide::inflate::decompress_to_vec_zlib(compressed).map_err(|_| "bad iCCP chunk")?;
    Ok(Some(icc))
}

/// A WebP file with an ICC profile: the extended format's VP8X header (flagging the profile, and
/// alpha if the image has any), the ICCP chunk, then the image's own chunks.
fn with_icc(webp: &[u8], icc: &[u8], w: usize, h: usize) -> Vec<u8> {
    let image: Vec<([u8; 4], &[u8])> = riff_chunks(webp).collect();
    let mut flags = 0x20; // ICC profile
    let has_alpha = |(kind, data): &([u8; 4], &[u8])| match kind {
        b"VP8X" => data[0] & 0x10 != 0,
        b"ALPH" => true,
        // the lossless header: signature, 14 + 14 bits of size, then alpha_is_used
        b"VP8L" => data.len() >= 5 && u32::from_le_bytes(data[1..5].try_into().unwrap()) >> 28 & 1 == 1,
        _ => false,
    };
    if image.iter().any(has_alpha) {
        flags |= 0x10;
    }
    let (w, h) = ((w - 1) as u32, (h - 1) as u32);
    let mut vp8x = vec![flags, 0, 0, 0];
    vp8x.extend_from_slice(&w.to_le_bytes()[..3]);
    vp8x.extend_from_slice(&h.to_le_bytes()[..3]);
    let mut body = b"WEBP".to_vec();
    body.extend(chunk(b"VP8X", &vp8x));
    body.extend(chunk(b"ICCP", icc));
    for (kind, data) in image.iter().filter(|(kind, _)| kind != b"VP8X") {
        body.extend(chunk(kind, data));
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_alpha_matches_the_full_encoder() {
        let (w, h) = (57, 39);
        let pixels: Vec<_> = (0..w * h).map(|i| RGBA::new(130, 10, 230, (i * 17 + i / w) as u8)).collect();
        let source = libwebp::Source::new(pixels.as_bytes(), w, h, true).unwrap();
        for effort in [0, 3, 5, 6] {
            for filtering in 0..=2 {
                let filters = source.alpha_filters(filtering, effort);
                let payload = filters.iter().map(|&f| source.alpha_trial(f, effort).unwrap()).min_by_key(Vec::len).unwrap();
                let direct = source
                    .encode(&libwebp::Lossy {
                        quality: 90.0,
                        method: effort,
                        sharp_yuv: true,
                        alpha_quality: 100,
                        alpha_filtering: filtering,
                        alpha_compression: true,
                        tuning: Default::default(),
                    })
                    .unwrap();
                let expected = riff_chunks(&direct).find(|(k, _)| k == b"ALPH").unwrap().1;
                assert_eq!(payload, expected, "effort={effort}, filter={filtering}");
            }
        }
    }

    #[test]
    fn a_spliced_alpha_plane_makes_libwebps_own_file() {
        let pixels: Vec<RGBA> = (0..120 * 70usize)
            .map(|i| RGBA::new((i % 120 * 2) as u8, (i / 120 * 3) as u8, (i * 7 % 256) as u8, ((i % 120 + i / 120) * 2 % 256) as u8))
            .collect();
        let vp8 = |file: &[u8]| riff_chunks(file).find(|(k, _)| k == b"VP8 ").unwrap().1.to_vec();
        let options = WebpOptions::default();
        for alpha_effort in [options.method, options.large_alpha_effort] {
            let lossies = Lossies::new(&pixels, 120, 70, &Settings::default(), alpha_effort, None).unwrap();
            for (quality, tuning) in [(30, tuning(&options)), (75, libwebp::Tuning::default()), (95, tuning(&options))] {
                let shipped = lossies.finished(lossies.tries(&[quality], tuning).unwrap().remove(0));
                let direct = libwebp::encode_lossy(pixels.as_bytes(), 120, 70, &lossies.settings(quality, tuning, true)).unwrap();
                assert_eq!(shipped.size, shipped.file.len());
                if alpha_effort == options.method {
                    assert_eq!(shipped.file, direct); // libwebp's own file
                } else {
                    // libwebp's VP8 data, and its pixels
                    assert_eq!(vp8(&shipped.file), vp8(&direct));
                    assert_eq!(decode(&shipped.file).unwrap().pixels, decode(&direct).unwrap().pixels);
                }
            }
        }
    }
}
