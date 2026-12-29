//! Full-resolution search and the per-image state shared by WebP's two targets.
use super::{full_auto_target, palette, par, BoxError, Report, Scorer, Search, Settings, Source, Variant, DEFAULT_VARIANTS, HIGH, REFERENCE};
use crate::codec::encode_palette;
use std::sync::Arc;

#[cfg(feature = "webp")]
pub(crate) struct WebpSearch<'a> {
    input: &'a [u8],
    bitmap: &'a crate::codec::Bitmap,
    full: Option<Search<'a>>,
}

#[cfg(feature = "webp")]
impl<'a> WebpSearch<'a> {
    pub fn new(input: &'a [u8], bitmap: &'a crate::codec::Bitmap, options: &Settings) -> Result<Self, BoxError> {
        let (w, h) = (bitmap.width, bitmap.height);
        let mut full = None;
        // A preview has its own pixel grid and target-dependent ranking. Keep
        // the ordinary independent searches there and bound retained indices.
        if w * h <= crate::PREVIEW_PIXELS && super::preview_factor(w, h, options.preview_pixels) == 1 {
            let mut search = Search::new(&bitmap.pixels, w, h, None, options);
            search.ensure_reference()?;
            full = Some(search);
        }
        Ok(Self { input, bitmap, full })
    }

    pub fn scorer(&self) -> Option<Scorer> {
        self.full.as_ref()?.reference.clone()
    }

    pub fn compress(&mut self, options: &Settings) -> Result<crate::Compressed, BoxError> {
        let Some(search) = self.full.as_mut() else {
            return crate::compress_decoded(self.input, self.bitmap, options);
        };
        if !search.evaluations.is_empty() {
            search.previous = std::mem::take(&mut search.evaluations);
            search.profile = Default::default();
        }
        let variants = super::searched_variants(search.pixels, options);
        let (searched, report) = search.full(&variants, options)?;
        crate::finish_still(self.input, self.bitmap, searched, report, options)
    }
}

impl Search<'_> {
    pub(super) fn ensure_reference(&mut self) -> Result<(), BoxError> {
        if self.reference.is_none() {
            let t = self.tick();
            self.reference = Some(Scorer::new(self.pixels, self.w, self.h)?);
            self.profile.reference += self.tick() - t;
        }
        Ok(())
    }

    pub(super) fn full(&mut self, variants: &[Variant], options: &Settings) -> Result<(Vec<u8>, Report), BoxError> {
        // Only build the median-cut checkpoint when this search will use it.
        let needs_cut = options.target.is_none() || variants.iter().any(|v| v.source != Source::Wu);
        if self.timing.is_none() && self.opaque && self.pixels.len() <= palette::Prepared::MAX_PIXELS && needs_cut && self.prepared.is_none() {
            let t = self.tick();
            let wu = variants.iter().any(|v| v.source == Source::Wu);
            self.prepared = Some(Arc::new(palette::Prepared::new(self.pixels, self.w, self.h, wu)));
            self.profile.quantize += self.tick() - t;
        }
        let target = match options.target {
            Some(target) => target,
            None => {
                if cfg!(feature = "parallel") && self.prepared.is_some() && variants == DEFAULT_VARIANTS {
                    self.initial_candidates(variants, options)?;
                }
                full_auto_target(self, variants)?
            }
        };
        let ((colors, variant), miss) = self.best(target, variants)?;
        let png = self.encoded((colors, variant)).to_vec();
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

    /// All these full-size candidates are required by the automatic target. Keep
    /// variants using the same palette together. Merge in deterministic order.
    fn initial_candidates(&mut self, variants: &[Variant], options: &Settings) -> Result<(), BoxError> {
        self.ensure_reference()?;
        let groups: Vec<_> = std::iter::once(std::slice::from_ref(&REFERENCE)).chain(variants.chunk_by(|a, b| a.source == b.source)).collect();
        let parts = par::map(&groups, |group| -> Result<_, String> {
            let mut part = Search::new(self.pixels, self.w, self.h, None, options);
            part.prepared = self.prepared.clone();
            part.reference = self.reference.clone();
            for &v in *group {
                part.evaluate(HIGH, v).map_err(|e| e.to_string())?;
            }
            Ok(part)
        });
        for part in parts {
            let part = part?;
            self.evaluations.extend(part.evaluations);
            self.palettes.extend(part.palettes);
            self.profile = self.profile.plus(part.profile);
        }
        Ok(())
    }

    pub(super) fn encode_finalists(&mut self, keys: &[(u32, Variant)]) {
        if !cfg!(feature = "parallel") || self.timing.is_some() || keys.len() < 2 || self.pixels.len() > crate::PREVIEW_PIXELS {
            return;
        }
        let t = self.tick();
        let missing: Vec<_> = keys.iter().copied().filter(|k| self.evaluations[k].png.is_none()).collect();
        let files = par::map(&missing, |key| {
            let e = &self.evaluations[key];
            encode_palette(&e.palette, &e.indices, self.w, self.h)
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
    fn doubled_rgbx_matches_explicit_enlargement() {
        // Odd dimensions exercise both SIMD row and column tails.
        let (w, h) = (173, 131);
        let source = pixels(w, h);
        let scorer = Scorer::new(&source, w, h).unwrap();
        assert_eq!(scorer.factor, 2);
        let mut distorted = source;
        for p in &mut distorted {
            p.g &= 0xf0;
        }
        let doubled: Vec<_> = (0..h * 2).flat_map(|y| (0..w * 2).map(move |x| (y / 2) * w + x / 2)).map(|i| distorted[i]).collect();
        use rgb::ComponentBytes;
        let input = super::super::slice(doubled.as_bytes(), w * 2, h * 2, true).unwrap();
        let expected = scorer.reference.compare_with_config(&input, &super::super::ssim_config()).unwrap();
        assert_eq!(scorer.score(&distorted).unwrap().to_bits(), expected.to_bits());
    }

    #[cfg(feature = "webp")]
    #[test]
    fn second_target_matches_independent_search() {
        let input = crate::codec::encode_rgba(&pixels(71, 53), 71, 53);
        let bitmap = crate::codec::decode(&input).unwrap();
        let options = Settings::default();
        let mut shared = WebpSearch::new(&input, &bitmap, &options).unwrap();
        let first = shared.compress(&options).unwrap();
        let second = Settings { target: Some(first.report.target - 7.0), ..options };
        let reused = shared.compress(&second).unwrap();
        let independent = crate::compress(&input, &second).unwrap();
        assert_eq!(reused.json(), independent.json());
        assert_eq!(reused.report.score.to_bits(), independent.report.score.to_bits());
        assert_eq!(reused.png, independent.png);
    }
}
