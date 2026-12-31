//! Immutable data shared by the palette searches of one small opaque image.
//! A per-channel sort order and optional GPU scratch buffers are reused across passes.
use super::{
    cuts::Cuts,
    histogram::{convert_counts, entries, histogram, pixel_ids, sort_counts},
    kmeans, median_cut, online, Color, Entry, MAX_ENTRIES, PLAIN,
};
use crate::{codec::Error, par, remap, Device, RGBA};

const EXACT_COUNT: usize = (1 << f32::MANTISSA_DIGITS) / u8::MAX as usize;

pub(crate) struct Prepared {
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    source: Option<std::sync::Mutex<crate::gpu::Source>>,
    pub maps: remap::Prepared,
    pub entries: Vec<Entry>,
    pub samples: Vec<Color>,
    cuts: Cuts,
    orders: super::median::Orders,
    plain: Option<Checkpoint>,
}

/// The plain palette stops after five iterations. The search's first pass can
/// continue from here, provided it also retains the exact tie-breaking hints.
struct Checkpoint {
    entries: Vec<Entry>,
    centers: Vec<Color>,
    assigned: Vec<u8>,
}

impl Prepared {
    pub const MAX_PIXELS: usize = par::WORKING_PIXELS;

    // Merged entries depend on the weights, so they cannot use a pixel-to-entry index.
    pub(super) fn has_ids(&self) -> bool {
        !self.maps.histogram_ids.is_empty()
    }

    pub fn new(pixels: &[RGBA], w: usize, h: usize, use_wu: bool, device: Device) -> Result<Self, Error> {
        debug_assert!(pixels.len() <= Self::MAX_PIXELS && pixels.iter().all(|p| p.a == 255));
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if device == Device::Gpu && pixels.len() >= crate::gpu::Source::MIN_PIXELS {
            if let Ok(grid) = crate::gpu::Source::histogram(pixels, MAX_ENTRIES) {
                let entries = convert_counts(&grid.counts);
                if let Some(maps) = remap::Prepared::indexed(w, h, &entries, grid.ids, &grid.source) {
                    let mut prepared = Self::finish(maps, entries, use_wu, device)?;
                    // On preview-sized grids the round trip for each
                    // feedback pass costs as much as counting on the host.
                    if pixels.len() > crate::PREVIEW_PIXELS {
                        prepared.source = Some(std::sync::Mutex::new(grid.source));
                    }
                    return Ok(prepared);
                }
            }
        }
        let (mut maps, mut counts) = par::join(|| remap::Prepared::new(pixels, w, h), || histogram(pixels, None));
        let (entries, ids) = if counts.len() <= MAX_ENTRIES {
            sort_counts(&mut counts);
            let ids = pixel_ids(pixels, &counts);
            (convert_counts(&counts), ids)
        } else {
            (entries(counts), Vec::new())
        };
        maps.histogram_ids = ids;
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if device == Device::Gpu && !maps.histogram_ids.is_empty() && entries.len() >= 16_384 {
            // Optional acceleration. Keep using CPU search on allocation failure.
            maps.lookup = crate::gpu::Assignments::new(&entries).ok().map(std::sync::Mutex::new);
        }
        Self::finish(maps, entries, use_wu, device)
    }

    fn finish(maps: remap::Prepared, entries: Vec<Entry>, use_wu: bool, device: Device) -> Result<Self, Error> {
        let samples = if use_wu {
            let indices: Vec<_> = online::sample_indices(maps.src.len()).collect();
            let mut colors = vec![[0.; super::DIM]; indices.len()];
            par::fill(&mut colors, 4096, |start, part| {
                for (dst, &i) in part.iter_mut().zip(&indices[start..]) {
                    *dst = maps.src[i];
                }
            });
            colors
        } else {
            Vec::new()
        };
        let mut cuts = Cuts::new(entries.len());
        let plain = if entries.len() > 256 {
            let mut entries = entries.clone();
            let mut centers = median_cut(&mut entries, 256, Some(&mut cuts));
            let assigned = kmeans(&entries, &mut centers, 0, PLAIN.rounds, None, device)?;
            Some(Checkpoint { entries, centers, assigned })
        } else {
            None
        };
        Ok(Self {
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            source: None,
            maps,
            entries,
            samples,
            cuts,
            plain,
            orders: Default::default(),
        })
    }

    pub(super) fn centers(&self, weights: Option<&[u8]>, colors: usize, rounds: usize, device: Device) -> Result<Vec<Color>, Error> {
        if weights.is_none() && colors == 256 && rounds >= PLAIN.rounds {
            if let Some(plain) = &self.plain {
                let mut centers = plain.centers.clone();
                if rounds > PLAIN.rounds {
                    kmeans(&plain.entries, &mut centers, 0, rounds - PLAIN.rounds, Some(&plain.assigned), device)?;
                }
                return Ok(centers);
            }
        }
        if weights.is_none() && self.cuts.covers(colors) {
            let plain = self.plain.as_ref().expect("cuts belong to a checkpoint");
            let (entries, mut centers) = self.cuts.replay(&self.entries, &plain.entries, colors);
            kmeans(&entries, &mut centers, 0, rounds, None, device)?;
            return Ok(centers);
        }
        let entries = match weights {
            None => self.entries.clone(),
            Some(weights) => self.weighted_entries(weights),
        };
        // Removing a zero-weight entry would invalidate the cached permutation.
        let same_order = weights.is_some() && self.has_ids() && entries.len() == self.entries.len();
        self.refine(entries, same_order, colors, rounds, device)
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(super) fn feedback(&self, indices: &[u8], palette: &[RGBA]) -> Option<Vec<Entry>> {
        let totals = self.source.as_ref()?.lock().ok()?.weights(indices, palette).ok()?;
        // All addends are positive integers. The host's run and bin sums
        // are exact when every intermediate fits the f32 integer range.
        // Check the actual totals so large flat backgrounds can qualify.
        if totals.iter().any(|&w| w > 1 << f32::MANTISSA_DIGITS) {
            return None;
        }
        Some(self.entries.iter().zip(totals).map(|(&(color, _), w)| (color, w as f32)).collect())
    }

    pub(super) fn refine(&self, mut entries: Vec<Entry>, same_order: bool, colors: usize, rounds: usize, device: Device) -> Result<Vec<Color>, Error> {
        if entries.len() <= colors {
            return Ok(entries.into_iter().map(|e| e.0).collect());
        }
        let mut centers = super::median::cut(&mut entries, colors, None, same_order.then_some(&self.orders));
        kmeans(&entries, &mut centers, 0, rounds, None, device)?;
        Ok(centers)
    }

    // Keep the hot counters contiguous. The uncached histogram sums equal
    // pixel runs first, which matters when the weighted total exceeds 2^24.
    fn weighted_entries(&self, weights: &[u8]) -> Vec<Entry> {
        // If even maximum weights sum exactly in f32, one integer add
        // per pixel gives the same result regardless of run boundaries.
        let positive = !weights.contains(&0);
        if positive && self.entries.iter().all(|&(_, count)| count <= EXACT_COUNT as f32) {
            let mut totals = vec![0u32; self.entries.len()];
            for (&id, &weight) in self.maps.histogram_ids.iter().zip(weights) {
                totals[id as usize] += u32::from(weight);
            }
            return self.entries.iter().zip(totals).map(|(&(color, _), weight)| (color, weight as f32)).collect();
        }
        let mut totals = vec![0f32; self.entries.len()];
        let mut last = self.maps.histogram_ids[0];
        let mut run = 0f32;
        for (&id, &weight) in self.maps.histogram_ids.iter().zip(weights) {
            if id != last {
                totals[last as usize] += run;
                last = id;
                run = 0.;
            }
            run += weight as f32;
        }
        totals[last as usize] += run;
        // Every entry came from at least one pixel. A positive weight
        // everywhere leaves the order and length of the histogram intact.
        if positive {
            return self.entries.iter().zip(totals).map(|(&(color, _), weight)| (color, weight)).collect();
        }
        self.entries.iter().zip(totals).filter_map(|(&(color, _), weight)| (weight > 0.).then_some((color, weight))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{wu_palette, SEARCH};

    #[test]
    fn weighted_histograms_keep_or_remove_zero_weight_colors() {
        let pixels: Vec<_> = (0..1024).map(|i| RGBA::new((i * 193) as u8, 10, 20, 255)).collect();
        let prepared = Prepared::new(&pixels, 32, 32, false, Device::Cpu).unwrap();
        for low in [0, 1] {
            let weights: Vec<_> = pixels.iter().map(|p| p.r.max(low)).collect();
            let mut counts = histogram(&pixels, Some(&weights));
            sort_counts(&mut counts);
            assert_eq!(prepared.weighted_entries(&weights), convert_counts(&counts));
        }
    }

    #[test]
    fn weighted_counts_match_run_order_at_f32_limit() {
        for n in [65_793, 65_794, 65_797] {
            let pixels = vec![RGBA::new(80, 130, 20, 255); n];
            let weights = vec![255; n];
            let prepared = Prepared::new(&pixels, n, 1, false, Device::Cpu).unwrap();
            assert_eq!(prepared.weighted_entries(&weights), convert_counts(&histogram(&pixels, Some(&weights))));
        }
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    #[ignore = "requires an OpenCL GPU"]
    fn small_palettes_and_reused_buffers_match_cpu() {
        for (w, h) in [(263, 137), (193, 101)] {
            let pixels: Vec<_> = (0..w * h).map(|i| RGBA::new(i as u8, (i >> 8) as u8, (i * 13) as u8, 255)).collect();
            let cpu = Prepared::new(&pixels, w, h, false, Device::Cpu).unwrap();
            let gpu = Prepared::new(&pixels, w, h, false, Device::Gpu).unwrap();
            assert!(gpu.maps.lookup.is_some());
            for colors in [15, 16, 23, 31, 32] {
                let expected = cpu.centers(None, colors, 3, Device::Cpu).unwrap();
                let actual = gpu.centers(None, colors, 3, Device::Gpu).unwrap();
                assert_eq!(expected, actual);
                let mut palette = super::super::palette_colors(expected);
                palette[1] = palette[0];
                let indices = |p: &Prepared| remap::remap(&pixels, w, h, &palette, 0., Some(&p.maps));
                assert!(indices(&cpu) == indices(&gpu));
            }
        }
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    #[ignore = "requires an OpenCL GPU"]
    fn gpu_feedback_matches_weighted_runs_and_defers_inexact_sums() {
        // More than 2^16 distinct colors, including the extreme RGB keys.
        // The black region can exceed the exact f32 range at high weights.
        let (w, h) = (769, 469);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let key = if i < 100_000 { 0 } else { 0xffffff - (i - 100_000) / 3 };
                RGBA::new((key >> 16) as u8, (key >> 8) as u8, key as u8, 255)
            })
            .collect();
        let cpu = Prepared::new(&pixels, w, h, true, Device::Cpu).unwrap();
        let gpu = Prepared::new(&pixels, w, h, true, Device::Gpu).unwrap();
        assert!(gpu.source.is_some());
        assert!(cpu.entries == gpu.entries && cpu.samples == gpu.samples);
        assert!(cpu.maps.histogram_ids == gpu.maps.histogram_ids);
        let palette = [pixels[0], pixels[100_000]];
        for period in [7, 3] {
            let indices: Vec<_> = (0..pixels.len()).map(|i| u8::from(i % period == 0)).collect();
            let weights: Vec<_> = pixels
                .iter()
                .zip(&indices)
                .map(|(p, &i)| {
                    let q = palette[i as usize];
                    p.r.abs_diff(q.r).max(p.g.abs_diff(q.g)).max(p.b.abs_diff(q.b)).saturating_add(32)
                })
                .collect();
            assert!(gpu.feedback(&indices, &palette).unwrap() == cpu.weighted_entries(&weights));
        }
        assert!(gpu.feedback(&vec![1; pixels.len()], &palette).is_none());
        assert_eq!(
            SEARCH.palette(&pixels, (w, h), 31, Some(&cpu), None, Device::Cpu).unwrap(),
            SEARCH.palette(&pixels, (w, h), 31, Some(&gpu), None, Device::Gpu).unwrap()
        );
    }

    #[test]
    fn cached_palettes_match_fresh_cuts_and_feedback() {
        // Repeated colors and runs, with enough distinct keys for the radix sort.
        let (w, h) = (117, 89);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let n = (i / 2) % 4501;
                RGBA::new(n as u8, (n >> 8) as u8, (n * 13) as u8, 255)
            })
            .collect();
        let cache = Prepared::new(&pixels, w, h, true, Device::Cpu).unwrap();
        assert!(cache.cuts.covers(143));
        for colors in [2, 33, 143, 256] {
            for quantizer in [&PLAIN, &SEARCH] {
                let fresh = quantizer.palette(&pixels, (w, h), colors, None, None, Device::Cpu).unwrap();
                assert_eq!(fresh, quantizer.palette(&pixels, (w, h), colors, Some(&cache), None, Device::Cpu).unwrap());
            }
            assert_eq!(wu_palette(&pixels, colors as usize, None), wu_palette(&pixels, colors as usize, Some(&cache)));
        }
    }

    #[test]
    fn large_histograms_keep_weighted_runs_and_wide_indices() {
        // More than u16::MAX distinct colors, and one total over 2^24.
        let (w, h) = (512, 320);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let n = if i % 5 < 3 { 0 } else { 1 + i / 5 * 2 + i % 5 - 3 };
                RGBA::new(n as u8, (n >> 8) as u8, (n >> 16) as u8, 255)
            })
            .collect();
        let weights: Vec<_> = (0..pixels.len()).map(|i| 255 - (i % 13) as u8).collect();
        let prepared = Prepared::new(&pixels, w, h, false, Device::Cpu).unwrap();
        assert!(prepared.entries.len() > u16::MAX as usize);
        assert_eq!(
            super::super::build(&pixels, Some(&weights), 13, 2, None, Device::Cpu).unwrap(),
            super::super::build(&pixels, Some(&weights), 13, 2, Some(&prepared), Device::Cpu).unwrap()
        );
    }
}
