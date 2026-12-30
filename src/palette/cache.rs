//! Immutable data shared by the palette searches of one small opaque image.
//! Build this before spawning independent searches. No worker waits for another
//! worker to initialize a cache while running nested Rayon tasks.
use super::{
    histogram::{convert_counts, entries, histogram, sort_counts},
    kmeans, median_cut, online, Color, Entry, MAX_ENTRIES, PLAIN,
};
use crate::{par, remap, RGBA};
use std::collections::HashMap;

pub(crate) struct Prepared {
    pub maps: remap::Prepared,
    pub entries: Vec<Entry>,
    pub samples: Vec<Color>,
    ids: Vec<u32>,
    cuts: Cuts,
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
        !self.ids.is_empty()
    }

    pub fn new(pixels: &[RGBA], w: usize, h: usize, use_wu: bool) -> Self {
        debug_assert!(pixels.len() <= Self::MAX_PIXELS && pixels.iter().all(|p| p.a == 255));
        let maps = remap::Prepared::new(pixels, w, h);
        let mut counts = histogram(pixels, None);
        let (entries, ids) = if counts.len() <= MAX_ENTRIES {
            sort_counts(&mut counts);
            let lookup: HashMap<_, _> = counts.iter().enumerate().map(|(i, e)| (e.0, i as u32)).collect();
            let mut ids = vec![0; pixels.len()];
            par::fill(&mut ids, 8192, |start, part| {
                for (dst, p) in part.iter_mut().zip(&pixels[start..]) {
                    *dst = lookup[p];
                }
            });
            (convert_counts(&counts), ids)
        } else {
            (entries(counts), Vec::new())
        };
        let samples = if use_wu {
            let indices: Vec<_> = online::sample_indices(pixels.len()).collect();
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
        let mut cuts = Cuts::default();
        let plain = (entries.len() > 256).then(|| {
            let mut entries = entries.clone();
            let mut centers = median_cut(&mut entries, 256, Some(&mut cuts));
            let assigned = kmeans(&entries, &mut centers, 0, PLAIN.rounds, None);
            Checkpoint { entries, centers, assigned }
        });
        Self { maps, entries, samples, ids, cuts, plain }
    }

    pub(super) fn centers(&self, weights: Option<&[u8]>, colors: usize, rounds: usize) -> Vec<Color> {
        if weights.is_none() && colors == 256 && rounds >= PLAIN.rounds {
            if let Some(plain) = &self.plain {
                let mut centers = plain.centers.clone();
                if rounds > PLAIN.rounds {
                    kmeans(&plain.entries, &mut centers, 0, rounds - PLAIN.rounds, Some(&plain.assigned));
                }
                return centers;
            }
        }
        let mut entries = self.entries.clone();
        if let Some(weights) = weights {
            for e in &mut entries {
                e.1 = 0.;
            }
            // Preserve run boundaries and the summation order of the uncached histogram.
            // With more than 65536 pixels the weighted totals can exceed 2^24.
            let mut last = self.ids[0];
            let mut run = 0f32;
            for (&id, &weight) in self.ids.iter().zip(weights) {
                if id != last {
                    entries[last as usize].1 += run;
                    last = id;
                    run = 0.;
                }
                run += weight as f32;
            }
            entries[last as usize].1 += run;
            entries.retain(|e| e.1 > 0.);
        }
        if entries.len() <= colors {
            return entries.into_iter().map(|e| e.0).collect();
        }
        let mut centers = match weights {
            None if self.cuts.covers(colors) => self.cuts.replay(&mut entries, colors),
            _ => median_cut(&mut entries, colors, None),
        };
        kmeans(&entries, &mut centers, 0, rounds, None);
        centers
    }
}

/// Each shorter median cut is a prefix of the same split sequence. Replay the
/// sorted ranges too, since k-means adds floating-point weights in that order.
#[derive(Default)]
pub(super) struct Cuts {
    splits: Vec<Split>,
    bytes: usize,
}

struct Split {
    index: usize,
    start: usize,
    sorted: Box<[Entry]>,
    left: Color,
    right: Color,
}

impl Cuts {
    pub fn record(&mut self, index: usize, start: usize, part: &[Entry], left: Color, right: Color) -> bool {
        self.bytes += std::mem::size_of_val(part);
        if self.bytes > 12 * 1024 * 1024 {
            return false;
        }
        self.splits.push(Split { index, start, sorted: part.into(), left, right });
        true
    }

    fn covers(&self, colors: usize) -> bool {
        colors > 1 && colors - 1 <= self.splits.len()
    }

    fn replay(&self, entries: &mut [Entry], colors: usize) -> Vec<Color> {
        let mut centers = Vec::with_capacity(colors);
        centers.push(self.splits[0].left);
        for split in &self.splits[..colors - 1] {
            centers[split.index] = split.left;
            centers.push(split.right);
            entries[split.start..split.start + split.sorted.len()].copy_from_slice(&split.sorted);
        }
        centers
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{wu_palette, SEARCH};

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
        let cache = Prepared::new(&pixels, w, h, true);
        assert!(cache.cuts.covers(143));
        for colors in [2, 33, 143, 256] {
            for quantizer in [&PLAIN, &SEARCH] {
                let fresh = quantizer.palette(&pixels, w, h, colors, None);
                assert_eq!(fresh, quantizer.palette(&pixels, w, h, colors, Some(&cache)));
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
        let prepared = Prepared::new(&pixels, w, h, false);
        assert!(prepared.entries.len() > u16::MAX as usize);
        assert_eq!(super::super::build(&pixels, Some(&weights), 13, 2, None), super::super::build(&pixels, Some(&weights), 13, 2, Some(&prepared)));
    }
}
