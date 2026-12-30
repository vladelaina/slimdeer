//! Full-resolution search and the per-image state shared by WebP's two targets.
use super::{full_auto_target, par, BoxError, Report, Scorer, Search, Settings, Variant, DEFAULT_VARIANTS};
use crate::codec::{encode_candidate, encode_palette};

/// State determined entirely by one pixel grid, independent of the target.
/// Leave evaluations, scores, rankings and counters in the individual pass.
/// In particular, a scored candidate from the first pass must not consume a
/// verification step or influence the fallback choice in the second.
#[derive(Default)]
pub(super) struct SourceCache {
    reference: Option<Scorer>,
    prepared: Option<std::sync::Arc<crate::palette::Prepared>>,
    palettes: std::collections::HashMap<(u32, super::Source), Vec<crate::RGBA>>,
}

impl SourceCache {
    pub(super) fn swap(&mut self, search: &mut Search<'_>) {
        std::mem::swap(&mut self.reference, &mut search.reference);
        std::mem::swap(&mut self.prepared, &mut search.prepared);
        std::mem::swap(&mut self.palettes, &mut search.palettes);
    }
}

#[cfg(feature = "webp")]
pub(crate) struct WebpSearch<'a> {
    input: Option<&'a [u8]>,
    bitmap: &'a crate::codec::Bitmap,
    full: Option<Search<'a>>,
    // Separate caches for the original grid and the downscaled preview.
    grids: Option<Box<[SourceCache; 2]>>,
}

#[cfg(feature = "webp")]
impl<'a> WebpSearch<'a> {
    pub fn new(input: Option<&'a [u8]>, bitmap: &'a crate::codec::Bitmap, options: &Settings) -> Result<Self, BoxError> {
        let (w, h) = (bitmap.width, bitmap.height);
        let mut full = None;
        let mut grids = None;
        if w * h <= crate::PREVIEW_PIXELS && super::preview_factor(w, h, options.preview_pixels) == 1 {
            let mut search = Search::new(&bitmap.pixels, w, h, None, options);
            search.ensure_reference()?;
            full = Some(search);
        } else if options.webp.fast && options.preview_pixels == crate::PREVIEW_PIXELS && w * h <= par::WORKING_PIXELS {
            let mut cache = Box::<[SourceCache; 2]>::default();
            cache[0].reference = Some(Scorer::on_device(&bitmap.pixels, w, h, options.device)?);
            grids = Some(cache);
        }
        Ok(Self { input, bitmap, full, grids })
    }

    pub fn scorer(&self) -> Option<Scorer> {
        self.full.as_ref().and_then(|s| s.reference.clone()).or_else(|| self.grids.as_ref()?[0].reference.clone())
    }

    fn searched(&mut self, options: &Settings) -> Result<(Vec<u8>, Report), BoxError> {
        let Some(search) = self.full.as_mut() else {
            let image = self.bitmap;
            return super::run_frames(&image.pixels, image.width, image.height, None, options, self.grids.as_deref_mut());
        };
        if !search.evaluations.is_empty() {
            search.previous = std::mem::take(&mut search.evaluations);
            search.profile = Default::default();
        }
        let variants = super::searched_variants(search.pixels, options);
        search.full(&variants, options)
    }

    pub fn compress(&mut self, options: &Settings) -> Result<crate::Compressed, BoxError> {
        let (searched, report) = self.searched(options)?;
        crate::finish_still(self.input, self.bitmap, &searched, report, options)
    }

    /// On bounded images the first palette PNG can be read while
    /// oxipng optimizes it. The caller must validate it against the final PNG.
    pub fn compress_ahead<T: Send>(
        &mut self,
        options: &Settings,
        ahead: impl FnOnce(&[u8]) -> Option<T> + Send,
    ) -> Result<(crate::Compressed, Option<T>), BoxError> {
        let (w, h) = (self.bitmap.width, self.bitmap.height);
        let overlap = options.webp.fast || w * h > crate::PREVIEW_PIXELS;
        if !overlap || !par::can_overlap() || w * h > par::WORKING_PIXELS || options.preview_pixels != crate::PREVIEW_PIXELS {
            return Ok((self.compress(options)?, None));
        }
        let (searched, report) = self.searched(options)?;
        let (png, candidate) =
            par::join(|| crate::finish_still(self.input, self.bitmap, &searched, report, options).map_err(|e| e.to_string()), || ahead(&searched));
        Ok((png?, candidate))
    }
}

impl Search<'_> {
    pub(super) fn ensure_reference(&mut self) -> Result<(), BoxError> {
        if self.reference.is_none() {
            let t = self.tick();
            self.reference = Some(Scorer::on_device(self.pixels, self.w, self.h, self.device)?);
            self.profile.reference += self.tick() - t;
        }
        Ok(())
    }

    pub(super) fn full(&mut self, variants: &[Variant], options: &Settings) -> Result<(Vec<u8>, Report), BoxError> {
        let target = match options.target {
            Some(target) => target,
            None => {
                if cfg!(feature = "parallel")
                    && self.opaque
                    && self.timing.is_none()
                    && self.pixels.len() <= crate::PREVIEW_PIXELS
                    && variants == DEFAULT_VARIANTS
                {
                    self.initial_candidates(variants)?;
                }
                full_auto_target(self, variants)?
            }
        };
        let ((colors, variant), miss) = self.best(target, variants)?;
        let png = self.encoded_with((colors, variant), encode_palette).to_vec();
        let score = self.evaluate(colors, variant)?;
        let report = Report {
            target,
            colors,
            variant,
            score,
            evaluations: self.scored().count(),
            checks: 0,
            miss,
            preview: 1,
            preview_score: score,
            frames: self.frames,
            preview_frames: 0,
            profile: self.profile,
        };
        Ok((png, report))
    }

    pub(super) fn encode_finalists(&mut self, keys: &[(u32, Variant)]) {
        if !cfg!(feature = "parallel") || self.timing.is_some() || keys.len() < 2 || self.pixels.len() > crate::PREVIEW_PIXELS {
            return;
        }
        let t = self.tick();
        let missing: Vec<_> = keys.iter().copied().filter(|k| self.evaluations[k].png.is_none()).collect();
        let files = par::map(&missing, |key| {
            let e = &self.evaluations[key];
            encode_candidate(&e.palette, &e.indices, self.w, self.h)
        });
        for (key, file) in missing.into_iter().zip(files) {
            self.evaluations.get_mut(&key).unwrap().png = Some(file);
        }
        self.profile.encode += self.tick() - t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RGBA;

    fn pixels(w: usize, h: usize) -> Vec<RGBA> {
        (0..w * h).map(|i| RGBA::new((i * 7) as u8, (i / w * 13) as u8, (i % 179) as u8, 255)).collect()
    }

    #[test]
    fn opaque_preview_matches_weighted_average_across_row_blocks() {
        // A transparent pixel in the dropped odd edge forces the weighted path
        // without changing any block that contributes to the preview.
        let (w, h) = (203, 131);
        let mut source = pixels(w, h);
        let actual = super::super::downscale(&source, w, h, 2, false);
        source.last_mut().unwrap().a = 0;
        assert_eq!(actual, super::super::downscale(&source, w, h, 2, false));
    }

    #[test]
    fn indexed_and_direct_scores_match_expanded_inputs() {
        use rgb::ComponentBytes;
        let (w, h) = (317, 189);
        let source = pixels(w, h);
        let scorer = Scorer::new(&source, w, h).unwrap();
        let reference = match scorer.reference.as_ref() {
            super::super::Reference::Cpu(r) => r,
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            _ => unreachable!(),
        };
        let config = super::super::ssim_config();
        let invalid = vec![7u8; w * h];
        assert!(reference.compare_rgbx8(source[..7].as_bytes(), Some(&invalid), &config).is_err());
        for count in [7, 256] {
            let palette = &source[..count];
            let ids: Vec<_> = (0..w * h).map(|i| (i % count) as u8).collect();
            let expanded: Vec<_> = ids.iter().map(|&i| palette[i as usize]).collect();
            let input = super::super::slice(expanded.as_bytes(), w, h, true).unwrap();
            let expected = reference.compare_with_config(&input, &config).unwrap().to_bits();
            assert_eq!(scorer.compare_palette(palette, &ids).unwrap().to_bits(), expected);
            assert_eq!(scorer.score(&expanded).unwrap().to_bits(), expected);
        }
        assert!(reference.compare_rgbx8(&[0; 4], Some(&vec![1; w * h]), &config).is_err());
        assert!(reference.compare_rgbx8(&[0; 4], None, &config).is_err());
    }

    #[test]
    fn exact_source_does_not_count_an_unused_preview_reference() {
        let settings = Settings::default();
        let original = vec![RGBA::new(54, 73, 218, 255); 80 * 80];
        let mut full = Search::new(&original, 80, 80, None, &settings);
        let mut preview = Search::new(&original[..40 * 40], 40, 40, None, &settings);
        super::super::previewed_auto_target(&mut full, &mut preview, &DEFAULT_VARIANTS).unwrap();
        assert!(!preview.is_scored((super::super::HIGH, super::super::REFERENCE)));
        assert_eq!(preview.scored().count(), DEFAULT_VARIANTS.len());
    }

    #[test]
    fn doubled_rgbx_matches_explicit_enlargement() {
        // Odd dimensions exercise both SIMD row and column tails.
        let (w, h) = (173, 131);
        let source = pixels(w, h);
        let scorer = Scorer::new(&source, w, h).unwrap();
        let reference = match scorer.reference.as_ref() {
            super::super::Reference::Cpu(r) => r,
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            _ => unreachable!(),
        };
        assert_eq!(scorer.factor, 2);
        let mut distorted = source;
        for p in &mut distorted {
            p.g &= 0xf0;
        }
        let doubled: Vec<_> = (0..h * 2).flat_map(|y| (0..w * 2).map(move |x| (y / 2) * w + x / 2)).map(|i| distorted[i]).collect();
        use rgb::ComponentBytes;
        let input = super::super::slice(doubled.as_bytes(), w * 2, h * 2, true).unwrap();
        let expected = reference.compare_with_config(&input, &super::super::ssim_config()).unwrap();
        assert_eq!(scorer.score(&distorted).unwrap().to_bits(), expected.to_bits());
    }

    #[cfg(feature = "webp")]
    #[test]
    fn second_target_matches_independent_search() {
        let input = crate::codec::encode_rgba(&pixels(71, 53), 71, 53);
        let bitmap = crate::codec::decode(&input).unwrap();
        let options = Settings::default();
        let mut shared = WebpSearch::new(Some(&input), &bitmap, &options).unwrap();
        let first = shared.compress(&options).unwrap();
        let second = Settings { target: Some(first.report.target - 7.0), ..options };
        let reused = shared.compress(&second).unwrap();
        let independent = crate::compress(&input, &second).unwrap();
        assert_eq!(reused.json(), independent.json());
        assert_eq!(reused.report.score.to_bits(), independent.report.score.to_bits());
        assert_eq!(reused.png, independent.png);
    }

    #[cfg(feature = "webp")]
    #[test]
    fn preview_reuses_sources_but_restarts_ranking_for_the_second_target() {
        let (width, height) = (701, 501);
        let bitmap = crate::codec::Bitmap { pixels: pixels(width, height), width, height };
        let mut options = Settings::default();
        options.webp.fast = true;
        let mut shared = WebpSearch::new(None, &bitmap, &options).unwrap();
        let first = shared.compress(&options).unwrap();
        assert!(first.report.preview > 1);
        let grids = shared.grids.as_ref().unwrap();
        assert!(grids.iter().all(|g| g.reference.is_some() && !g.palettes.is_empty()));
        let second = Settings { target: Some(first.report.target - 5.0), ..options };
        let reused = shared.compress(&second).unwrap();
        let independent = crate::compress_decoded(None, &bitmap, &second).unwrap();
        assert_eq!(reused.json(), independent.json());
        assert_eq!(reused.report.score.to_bits(), independent.report.score.to_bits());
        assert!(reused.png == independent.png);
    }
}
