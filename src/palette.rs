//! Palettes: a weighted median cut (each box split where it most reduces the squared error) refined
//! by weighted k-means, in the color space of color.rs; plus the palettes the search tries besides
//! its own (plain, refined, Wu's) and the exact palette of an image with few colors.

use std::collections::{HashMap, HashSet};

use crate::color::{distance, to_color, to_rgba, Color, Nearest, DIM};
use crate::{codec::Error, par, Device, RGBA};

mod cache;
mod cuts;
mod median;
use median::median_cut;
mod histogram;
use histogram::{entries, histogram};
mod online;
pub(crate) use cache::Prepared;
type Entry = (Color, f32);

/// Palettes are built from at most this many histogram entries: past it, colors that differ only in
/// their lowest bits are merged (their weighted mean), which keeps k-means quick on photos.
const MAX_ENTRIES: usize = 1 << 18;
/// Histogram bins per axis for Wu's quantizer (Oklab L, a, b), over the range sRGB colors cover
/// (scaled as in color.rs).
const WU_BINS: [usize; 3] = [32, 16, 16];
const WU_RANGES: [(f32, f32); 3] = [(0.0, 255.0), (-0.2339 * 255.0, 0.2763 * 255.0), (-0.3116 * 255.0, 0.1986 * 255.0)];
/// Pixels sampled by online k-means: past this, more barely move the centers.
const ONLINE_SAMPLES: usize = 1 << 18;
/// Colors per parallel task when k-means picks their nearest centers.
const PICK_SLICE: usize = 256;

/// How a palette is built: k-means rounds, and the error-feedback gain (None: a single pass). With
/// feedback the palette is built twice: the first one, remapped without dithering, measures how far
/// each pixel lands from its color, and the second pass weighs pixels by 32 + gain × that error, so
/// rare but distinct colors (accent icons, text) get entries instead of losing them to large areas
/// of near-identical shades.
pub struct Quantizer {
    pub rounds: usize,
    pub feedback: Option<f32>,
}

/// The search's own palettes.
pub const SEARCH: Quantizer = Quantizer { rounds: 8, feedback: Some(1.0) };
/// Plain palettes: auto mode's reference and the 256-color extras (search.rs).
pub const PLAIN: Quantizer = Quantizer { rounds: 5, feedback: None };

impl Quantizer {
    /// Palette of at most `colors` entries.
    pub fn palette(
        &self,
        pixels: &[RGBA],
        (w, h): (usize, usize),
        colors: u32,
        prepared: Option<&Prepared>,
        maps: Option<&crate::remap::Prepared>,
        device: Device,
    ) -> Result<Vec<RGBA>, Error> {
        let mut palette = build(pixels, None, colors as usize, self.rounds, prepared, device)?;
        if let Some(gain) = self.feedback {
            let indices = crate::remap::remap(pixels, w, h, &palette, 0.0, prepared.map(|p| &p.maps).or(maps));
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            if gain == 1.0 && device == Device::Gpu {
                if let Some(cache) = prepared {
                    if let Some(entries) = cache.feedback(&indices, &palette) {
                        return Ok(palette_colors(cache.refine(entries, true, colors as usize, self.rounds, device)?));
                    }
                }
            }
            let mut map = vec![0; pixels.len()];
            par::fill(&mut map, 8192, |start, chunk| {
                for ((dst, p), &i) in chunk.iter_mut().zip(&pixels[start..]).zip(&indices[start..]) {
                    let q = palette[i as usize];
                    let err = p.r.abs_diff(q.r).max(p.g.abs_diff(q.g)).max(p.b.abs_diff(q.b)).max(p.a.abs_diff(q.a));
                    *dst = if gain == 1.0 { err.saturating_add(32) } else { (32.0 + gain * err as f32).min(255.0) as u8 };
                }
            });
            palette = build(pixels, Some(&map), colors as usize, self.rounds, prepared, device)?;
        }
        Ok(palette)
    }
}

/// Weighted Lloyd iterations; the first `fixed` centers stay put. A center left with no colors
/// moves to the worst-served color.
fn kmeans(entries: &[Entry], centers: &mut [Color], fixed: usize, iterations: usize, previous: Option<&[u8]>, device: Device) -> Result<Vec<u8>, Error> {
    let mut assigned = previous.map_or_else(|| vec![0; entries.len()], |a| a.to_vec());
    let mut picks: Vec<u8> = vec![0; entries.len()];
    // Means of opaque entries and replacements drawn from them stay opaque.
    let opaque = entries.iter().all(|(c, _)| c[..3] == c[3..]) && centers.iter().all(|c| c[..3] == c[3..]);
    // Small palettes and histograms cost more to transfer than to search locally.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let mut gpu = if device == Device::Gpu && opaque && entries.len() >= 16_384 && centers.len() >= 16 {
        // Smaller palettes used to run entirely on CPU. Keep that path
        // available when the optional GPU allocation or dispatch fails.
        match crate::gpu::Assignments::new(entries) {
            Ok(assignments) => Some(assignments),
            Err(_) if centers.len() < 32 => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let _ = device;
    for it in 0..iterations {
        let mut nearest = None;
        // The nearest centers, in slices much finer than par::CHUNK: an image's colors are often
        // only one or two chunks, which left most threads idle. The sums below still add up in
        // CHUNK-sized parts and color order, so the centers come out the same.
        let use_hint = it > 0 || previous.is_some();
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let accelerated = match gpu.as_mut().map(|g| g.pick(centers, &mut picks)) {
            Some(Ok(())) => true,
            Some(Err(err)) if centers.len() >= 32 => return Err(err),
            _ => {
                gpu = None;
                false
            }
        };
        #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
        let accelerated = false;
        if accelerated {
            // Index 255 can mean a tie, or the last of 256 centers. All
            // other indices already have a unique winner. Keep the CPU's
            // exact tie order without building its index on every round.
            const LANES: usize = 64;
            for (block, chunk) in picks.chunks_mut(LANES).enumerate() {
                if !chunk.contains(&u8::MAX) {
                    continue;
                }
                let search = nearest.get_or_insert_with(|| Nearest::new(centers));
                for (offset, pick) in chunk.iter_mut().enumerate() {
                    if *pick == u8::MAX {
                        let i = block * LANES + offset;
                        *pick = search.find_opaque(&entries[i].0, use_hint.then_some(assigned[i])).0;
                    }
                }
            }
        } else {
            let nearest = nearest.insert(Nearest::new(centers));
            par::fill(&mut picks, PICK_SLICE, |offset, slice| {
                for (((c, _), pick), &last) in entries[offset..].iter().zip(slice).zip(&assigned[offset..]) {
                    let hint = use_hint.then_some(last);
                    *pick = if opaque { nearest.find_opaque(c, hint) } else { nearest.find(c, hint) }.0;
                }
            });
        }
        let parts = par::chunked(entries, |offset, chunk| {
            let mut sums = vec![([0f64; DIM], 0f64); centers.len()];
            for (e, (c, w)) in chunk.iter().enumerate() {
                let s = &mut sums[picks[offset + e] as usize];
                for k in 0..if opaque { 3 } else { DIM } {
                    s.0[k] += *w as f64 * c[k] as f64;
                }
                s.1 += *w as f64;
            }
            sums
        });
        std::mem::swap(&mut assigned, &mut picks);
        let mut sums = vec![([0f64; DIM], 0f64); centers.len()];
        for part in parts {
            for (s, p) in sums.iter_mut().zip(part) {
                for k in 0..DIM {
                    s.0[k] += p.0[k];
                }
                s.1 += p.1;
            }
        }
        let empty: Vec<usize> = (fixed..centers.len()).filter(|&i| sums[i].1 == 0.0).collect();
        if !empty.is_empty() {
            // Distances use the previous centers, before updating any of them.
            let nearest = nearest.get_or_insert_with(|| Nearest::new(centers));
            let mut errors: Vec<(f32, usize)> = entries.iter().enumerate().map(|(e, (c, w))| (w * distance(c, nearest.color(assigned[e])), e)).collect();
            errors.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (i, (_, e)) in empty.into_iter().zip(errors) {
                centers[i] = entries[e].0;
            }
        }
        for i in fixed..centers.len() {
            let (s, total) = sums[i];
            if total > 0.0 {
                centers[i] = s.map(|v| (v / total) as f32);
                if opaque {
                    centers[i].copy_within(..3, 3);
                }
            }
        }
    }
    Ok(assigned)
}

/// Wu's color quantizer (Xiaolin Wu, "Efficient Statistical Computations for Optimal Color
/// Quantization", Graphics Gems II, 1991) on the first three coordinates (opaque Oklab): the
/// histogram binned WU_BINS over the range sRGB covers, then the box whose colors vary most is
/// split, along the axis and at the bin that leaves the two halves the least squared error, until
/// there are `k` boxes. Returns their means.
fn wu(entries: &[(Color, f32)], k: usize) -> Vec<Color> {
    #[derive(Clone, Copy, Default)]
    struct Moments {
        w: f64,
        m: [f64; 3],
        q: f64,
    }
    impl Moments {
        fn add(&mut self, o: &Moments, sign: f64) {
            self.w += sign * o.w;
            for a in 0..3 {
                self.m[a] += sign * o.m[a];
            }
            self.q += sign * o.q;
        }
        /// |sum|² / weight: the larger the two halves' total, the less squared error they leave.
        fn spread(&self) -> f64 {
            self.m.iter().map(|m| m * m).sum::<f64>() / self.w
        }
    }
    let n = WU_BINS.map(|b| b + 1);
    let at = |i: [usize; 3]| (i[0] * n[1] + i[1]) * n[2] + i[2];
    let bin = |v: f32, a: usize| {
        let (lo, hi) = WU_RANGES[a];
        (((v - lo) / (hi - lo) * WU_BINS[a] as f32).max(0.0) as usize).min(WU_BINS[a] - 1) + 1
    };
    let mut cells = vec![Moments::default(); n[0] * n[1] * n[2]];
    for (c, w) in entries {
        let cell = &mut cells[at([bin(c[0], 0), bin(c[1], 1), bin(c[2], 2)])];
        let w = *w as f64;
        cell.w += w;
        for a in 0..3 {
            cell.m[a] += w * c[a] as f64;
        }
        cell.q += w * (0..3).map(|a| (c[a] as f64).powi(2)).sum::<f64>();
    }
    // cumulative sums along each axis: cells[i] then holds the moments of the box (0, i]
    for axis in 0..3 {
        for i in 0..n[0] {
            for j in 0..n[1] {
                for l in 0..n[2] {
                    let idx = [i, j, l];
                    if idx[axis] == 0 {
                        continue;
                    }
                    let mut prev = idx;
                    prev[axis] -= 1;
                    let p = cells[at(prev)];
                    cells[at(idx)].add(&p, 1.0);
                }
            }
        }
    }
    // a box is (lo, hi] on each axis, in cumulative-index space
    let volume = |b: &[[usize; 2]; 3]| {
        let mut v = Moments::default();
        for corner in 0..8 {
            let idx = [0, 1, 2].map(|a| b[a][(corner >> a) & 1]);
            // inclusion–exclusion: minus for each lower bound among the corner's coordinates
            let sign = if (corner as u32).count_ones() % 2 == 1 { 1.0 } else { -1.0 };
            v.add(&cells[at(idx)], sign);
        }
        v
    };
    let variance = |b: &[[usize; 2]; 3]| {
        let v = volume(b);
        if v.w > 0.0 {
            v.q - v.spread()
        } else {
            0.0
        }
    };
    let mut boxes = vec![[[0, WU_BINS[0]], [0, WU_BINS[1]], [0, WU_BINS[2]]]];
    let mut spreads = vec![variance(&boxes[0])];
    while boxes.len() < k {
        let Some(i) = (0..boxes.len()).filter(|&i| spreads[i] > 0.0).max_by(|&a, &b| spreads[a].total_cmp(&spreads[b])) else {
            break;
        };
        let whole = volume(&boxes[i]);
        let mut best: Option<(f64, usize, usize)> = None;
        for axis in 0..3 {
            let [from, to] = boxes[i][axis];
            for cut in from + 1..to {
                let mut half = boxes[i];
                half[axis][1] = cut;
                let first = volume(&half);
                let mut rest = whole;
                rest.add(&first, -1.0);
                if first.w <= 0.0 || rest.w <= 0.0 {
                    continue;
                }
                let gain = first.spread() + rest.spread();
                if best.is_none_or(|(g, _, _)| gain > g) {
                    best = Some((gain, axis, cut));
                }
            }
        }
        let Some((_, axis, cut)) = best else {
            spreads[i] = 0.0;
            continue;
        };
        let mut second = boxes[i];
        boxes[i][axis][1] = cut;
        second[axis][0] = cut;
        spreads[i] = variance(&boxes[i]);
        spreads.push(variance(&second));
        boxes.push(second);
    }
    boxes
        .iter()
        .map(volume)
        .filter(|v| v.w > 0.0)
        .map(|v| {
            let mean = v.m.map(|m| (m / v.w) as f32);
            [mean[0], mean[1], mean[2], mean[0], mean[1], mean[2]]
        })
        .collect()
}

/// A palette for an opaque image from Wu's quantizer refined by online k-means; None if any pixel
/// is translucent.
pub fn wu_palette(pixels: &[RGBA], colors: usize, prepared: Option<&Prepared>) -> Option<Vec<RGBA>> {
    if pixels.iter().any(|p| p.a < 255) || colors == 0 {
        return None;
    }
    let local;
    let entries = if let Some(p) = prepared {
        &p.entries
    } else {
        local = entries(histogram(pixels, None));
        &local
    };
    let mut centers: Vec<Color> = if entries.len() <= colors { entries.iter().map(|e| e.0).collect() } else { wu(entries, colors) };
    if entries.len() > colors {
        online::refine(pixels, &mut centers, prepared);
    }
    Some(palette_colors(centers))
}

/// A palette of at most `colors` entries. Pixels count by `weights` (an importance map, 0–255) when
/// given. A fully transparent entry is kept if any pixel is.
fn build(pixels: &[RGBA], weights: Option<&[u8]>, colors: usize, rounds: usize, prepared: Option<&Prepared>, device: Device) -> Result<Vec<RGBA>, Error> {
    if let Some(p) = prepared.filter(|p| weights.is_none() || p.has_ids()) {
        return Ok(palette_colors(p.centers(weights, colors, rounds, device)?));
    }
    let mut counts = histogram(pixels, weights);
    let mut pinned: Vec<Color> = Vec::new();
    if pixels.iter().any(|p| p.a == 0) {
        pinned.push(to_color(RGBA::new(0, 0, 0, 0)));
        counts.retain(|e| e.0.a > 0);
    }
    let mut entries = entries(counts);
    let free = colors.saturating_sub(pinned.len());
    let mut centers = pinned.clone();
    if entries.len() <= free {
        centers.extend(entries.iter().map(|e| e.0));
    } else if free > 0 {
        centers.extend(median_cut(&mut entries, free, None));
        kmeans(&entries, &mut centers, pinned.len(), rounds, None, device)?;
    }
    Ok(palette_colors(centers))
}

fn palette_colors(centers: Vec<Color>) -> Vec<RGBA> {
    let mut out: Vec<RGBA> = Vec::with_capacity(centers.len());
    for c in centers {
        let c = to_rgba(c);
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Lloyd (k-means) iterations on a palette's opaque entries over the image's opaque colors, each
/// color weighted by its pixel count times its distance to its entry to the power `power - 2`: 2 is
/// plain k-means, 3 pulls entries toward the worst-served colors, which plain palettes leave a
/// little further off than TinyPNG's (the same mean error, a larger 99th percentile; FINDINGS.md
/// round 9), costing most where full dithering has to make up for it. Translucent entries are kept.
pub fn refine_palette(pixels: &[RGBA], palette: &[RGBA], iterations: usize, power: f64) -> Vec<RGBA> {
    let entries = entries(histogram(pixels, None).into_iter().filter(|(c, _)| c.a == 255).collect());
    let mut centers: Vec<Color> = palette.iter().filter(|c| c.a == 255).map(|&c| to_color(c)).collect();
    for _ in 0..iterations {
        let nearest = Nearest::new(&centers);
        let parts = par::chunked(&entries, |_, chunk| {
            let mut sums = vec![([0f64; DIM], 0f64); centers.len()];
            for (c, n) in chunk {
                let (i, d) = nearest.find(c, None);
                let weight = *n as f64 * libm::pow((d.sqrt() as f64).max(0.03), power - 2.0);
                let s = &mut sums[i as usize];
                for k in 0..DIM {
                    s.0[k] += weight * c[k] as f64;
                }
                s.1 += weight;
            }
            sums
        });
        for (i, center) in centers.iter_mut().enumerate() {
            let (mut sum, mut total) = ([0f64; DIM], 0f64);
            for part in &parts {
                for k in 0..DIM {
                    sum[k] += part[i].0[k];
                }
                total += part[i].1;
            }
            if total > 0.0 {
                *center = sum.map(|v| (v / total) as f32);
            }
        }
    }
    let mut out: Vec<RGBA> = centers.into_iter().map(to_rgba).collect();
    out.extend(palette.iter().copied().filter(|c| c.a < 255));
    out.sort_by_key(|c| (c.r, c.g, c.b, c.a));
    out.dedup();
    out
}

/// Whether the image has at most 256 colors (fully transparent pixels count as one), like
/// exact_palette but without building anything.
pub fn fits_palette(pixels: &[RGBA]) -> bool {
    let mut seen = HashSet::new();
    let mut last = None;
    for p in pixels {
        let p = if p.a == 0 { RGBA::new(0, 0, 0, 0) } else { *p };
        if last != Some(p) {
            last = Some(p);
            if seen.insert(p) && seen.len() > 256 {
                return false;
            }
        }
    }
    true
}

/// The image as an exact palette, if it has at most 256 colors (fully transparent pixels count as one).
pub fn exact_palette(pixels: &[RGBA]) -> Option<(Vec<RGBA>, Vec<u8>)> {
    let mut palette: Vec<RGBA> = Vec::new();
    let mut index: HashMap<RGBA, u8> = HashMap::new();
    let mut indices = Vec::with_capacity(pixels.len());
    for p in pixels {
        let p = if p.a == 0 { RGBA::new(0, 0, 0, 0) } else { *p };
        let k = match index.get(&p) {
            Some(&k) => k,
            None if palette.len() < 256 => {
                palette.push(p);
                index.insert(p, (palette.len() - 1) as u8);
                (palette.len() - 1) as u8
            }
            None => return None,
        };
        indices.push(k);
    }
    Some((palette, indices))
}
