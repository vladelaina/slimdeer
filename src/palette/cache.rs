//! Immutable data shared by the palette searches of one small opaque image.
//! Build this before spawning independent searches. No worker waits for another
//! worker to initialize a cache while running nested Rayon tasks.
use super::{convert_counts, histogram, kmeans, median_cut, online, sort_counts, Color, Entry, PLAIN};
use crate::{remap, RGBA};
use std::collections::HashMap;

pub(crate) struct Prepared {
    pub maps: remap::Prepared,
    pub entries: Vec<Entry>,
    pub samples: Vec<Color>,
    ids: Vec<u16>,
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
    // A pixel index fits in u16, and even 255 * 65536 is exactly representable
    // in f32. Per-color sums therefore match the original run-based histogram.
    pub const MAX_PIXELS: usize = 1 << 16;

    pub fn new(pixels: &[RGBA], w: usize, h: usize, use_wu: bool) -> Self {
        debug_assert!(pixels.len() <= Self::MAX_PIXELS && pixels.iter().all(|p| p.a == 255));
        let maps = remap::Prepared::new(pixels, w, h);
        let mut counts = histogram(pixels, None);
        sort_counts(&mut counts);
        let entries = convert_counts(&counts);
        let lookup: HashMap<_, _> = counts.iter().enumerate().map(|(i, e)| (e.0, i as u16)).collect();
        let ids = pixels.iter().map(|p| lookup[p]).collect();
        let samples = if use_wu { online::sample_indices(pixels.len()).map(|i| maps.src[i]).collect() } else { Vec::new() };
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
            for (&i, &weight) in self.ids.iter().zip(weights) {
                entries[i as usize].1 += weight as f32;
            }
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
}
