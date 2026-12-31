//! Source maps shared by the remapping passes on a single pixel grid.
use super::{distance, par, to_color, Color, ALPHA_STEP, BAND, DIM, FADE_FROM, RGBA, SMOOTH_RADIUS};
use std::collections::HashMap;

/// Source-only maps used both by the feedback pass and by every dither level.
/// The caller only retains them for small still images.
pub(crate) struct Prepared {
    pub(crate) src: Vec<Color>,
    // Unmerged position in the global histogram, shared with feedback weights.
    pub(crate) histogram_ids: Vec<u32>,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(crate) lookup: Option<std::sync::Mutex<crate::gpu::Assignments>>,
    pub(super) contrast: Vec<f32>,
    pub(super) smooth: Vec<bool>,
    pub(super) dithered: Vec<bool>,
    // Local to each band. The first lookup still uses the actual dither hint.
    pub(super) bands: Vec<Band>,
}

pub(super) struct Band {
    pub(super) ids: Vec<u32>,
    pub(super) colors: usize,
}

impl Band {
    // Bound both memory and probe length. If a cluster gets too long the
    // caller rebuilds the entire band with the ordinary randomized map.
    fn compact(part: &[RGBA]) -> Option<Self> {
        if part.len() > 70_000 || !part.iter().all(|p| p.a == 255) {
            return None;
        }
        let size = (part.len() * 2).next_power_of_two();
        let mut slots = vec![0u64; size];
        let mut colors = 0;
        let mut ids = Vec::with_capacity(part.len());
        'pixels: for p in part {
            // Opaque keys always have a nonzero top byte. Zero marks an empty slot.
            let key = u32::from_le_bytes([p.r, p.g, p.b, p.a]);
            let hash = (key ^ (key >> 16)).wrapping_mul(0x7feb352d);
            let hash = (hash ^ (hash >> 15)).wrapping_mul(0x846ca68b);
            let mut at = hash as usize & (size - 1);
            for _ in 0..64 {
                let slot = slots[at];
                if slot as u32 == key {
                    ids.push((slot >> 32) as u32);
                    continue 'pixels;
                }
                if slot == 0 {
                    slots[at] = key as u64 | (colors as u64) << 32;
                    ids.push(colors as u32);
                    colors += 1;
                    continue 'pixels;
                }
                at = (at + 1) & (size - 1);
            }
            return None;
        }
        Some(Self { ids, colors })
    }
}

impl Prepared {
    pub fn new(pixels: &[RGBA], w: usize, h: usize) -> Self {
        let mut maps = Self::prepare(pixels, w, h, true);
        let bands: Vec<_> = pixels.chunks(BAND * w).collect();
        maps.bands = par::map(&bands, |part| {
            if let Some(band) = Band::compact(part) {
                return band;
            }
            let mut lookup = HashMap::with_capacity(part.len().min(par::CHUNK));
            let ids = part
                .iter()
                .map(|p| {
                    let next = lookup.len() as u32;
                    *lookup.entry(*p).or_insert(next)
                })
                .collect();
            Band { ids, colors: lookup.len() }
        });
        maps
    }

    pub(super) fn prepare(pixels: &[RGBA], w: usize, h: usize, may_dither: bool) -> Self {
        // Colors repeat (runs, flat areas): convert each run once, and look up a pixel that takes no
        // error by its color.
        let mut src: Vec<Color> = vec![[0.0; DIM]; pixels.len()];
        par::fill(&mut src, par::CHUNK, |offset, chunk| {
            for i in 0..chunk.len() {
                let k = offset + i;
                chunk[i] = if i > 0 && pixels[k - 1] == pixels[k] { chunk[i - 1] } else { to_color(pixels[k]) };
            }
        });
        let contrast = contrast_map(&src, w);
        let smooth = smooth_map(&contrast, w, h);
        let dithered = if may_dither || smooth.contains(&true) { ditherable(pixels, w, h) } else { Vec::new() };
        Self {
            src,
            contrast,
            smooth,
            dithered,
            bands: Vec::new(),
            histogram_ids: Vec::new(),
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            lookup: None,
        }
    }
}

/// Which pixels take and pass on dithering error: opaque ones, and translucent ones where alpha
/// changes gently (ALPHA_STEP). Error spread through anti-aliased edges into what they border cost
/// up to 4 points on line art over transparency, so pixels on an alpha edge, and transparent ones,
/// take the nearest entry instead.
fn ditherable(pixels: &[RGBA], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![true; pixels.len()];
    par::fill(&mut out, par::CHUNK, |offset, chunk| {
        for (i, v) in chunk.iter_mut().enumerate() {
            let k = offset + i;
            let a = pixels[k].a;
            if a == 255 {
                continue;
            }
            let (x, y) = (k % w, k / w);
            let gentle = |nx: usize, ny: usize| nx >= w || ny >= h || pixels[ny * w + nx].a.abs_diff(a) <= ALPHA_STEP;
            *v = a > 0 && gentle(x.wrapping_sub(1), y) && gentle(x + 1, y) && gentle(x, y.wrapping_sub(1)) && gentle(x, y + 1);
        }
    });
    out
}

/// Each horizontal edge serves the next pixel, each vertical edge the next row.
/// Only the boundaries between parallel blocks are calculated twice.
fn contrast_map(pixels: &[Color], w: usize) -> Vec<f32> {
    let mut out = vec![0.; pixels.len()];
    par::fill(&mut out, 8 * w, |start, block| {
        let mut up = vec![0.; w];
        if start >= w {
            for x in 0..w {
                up[x] = distance(&pixels[start - w + x], &pixels[start + x]);
            }
        }
        for (y, row) in block.chunks_exact_mut(w).enumerate() {
            let mut left = 0f32;
            for (x, v) in row.iter_mut().enumerate() {
                let i = start + y * w + x;
                let right = if x + 1 < w { distance(&pixels[i], &pixels[i + 1]) } else { 0. };
                let down = if i + w < pixels.len() { distance(&pixels[i], &pixels[i + w]) } else { 0. };
                *v = left.max(right).max(up[x]).max(down).sqrt();
                left = right;
                up[x] = down;
            }
        }
    });
    out
}

/// Pixels in smooth gradients (skin, sky, shading, soft shadows): some contrast within
/// SMOOTH_RADIUS, none past FADE_FROM. Mapped to their nearest entries they posterize into flat
/// patches with contours between them, which looks worse than dithering's grain although
/// SSIMULACRA2 and butteraugli both score it higher, so every variant dithers them
/// (SMOOTH_DITHER). Flat areas, edges and texture are left to the variant.
fn smooth_map(contrast: &[f32], w: usize, h: usize) -> Vec<bool> {
    const R: usize = SMOOTH_RADIUS;
    const WIDTH: usize = 2 * R + 1;
    let mut rows = vec![0.; contrast.len()];
    par::fill(&mut rows, 8 * w, |offset, part| {
        for (row, line) in part.chunks_exact_mut(w).zip(contrast[offset..].chunks_exact(w)) {
            let edge = |x: usize| line[x.saturating_sub(R)..=(x + R).min(w - 1)].iter().copied().fold(0., f32::max);
            for x in 0..R.min(w) {
                row[x] = edge(x);
            }
            for (dst, window) in row.iter_mut().skip(R).zip(line.array_windows::<WIDTH>()) {
                *dst = window.iter().copied().fold(0., f32::max);
            }
            for x in w.saturating_sub(R)..w {
                row[x] = edge(x);
            }
        }
    });
    let mut out = vec![false; contrast.len()];
    par::fill(&mut out, 8 * w, |offset, part| {
        for (dy, row) in part.chunks_exact_mut(w).enumerate() {
            let y = offset / w + dy;
            // Repeating the boundary row does not change the maximum.
            let lines: [&[f32]; WIDTH] = std::array::from_fn(|j| {
                let i = (y + j).saturating_sub(R).min(h - 1) * w;
                &rows[i..i + w]
            });
            for (x, dst) in row.iter_mut().enumerate() {
                let most = lines.iter().fold(0f32, |m, line| m.max(line[x]));
                *dst = most > 0. && most <= FADE_FROM;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_bands_preserve_first_occurrence_and_fall_back() {
        let black = RGBA::new(0, 0, 0, 255);
        let red = RGBA::new(255, 0, 0, 255);
        let blue = RGBA::new(0, 0, 255, 255);
        let band = Band::compact(&[red, black, red, blue, black]).unwrap();
        assert_eq!(band.ids, [0, 1, 0, 2, 1]);
        assert_eq!(band.colors, 3);
        assert!(Band::compact(&[RGBA::new(0, 0, 0, 0)]).is_none());
        assert!(Band::compact(&vec![black; 70_001]).is_none());
    }

    #[test]
    fn three_channel_errors_keep_the_same_gradient_indices() {
        let (w, h) = (151, 139);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let value = (30 + (i % w) / 2 + i / w) as u8;
                RGBA::new(value, value / 2, 255 - value, 255)
            })
            .collect();
        let palette: Vec<_> = pixels.iter().step_by(701).copied().collect();
        let maps = Prepared::new(&pixels, w, h);
        assert!(maps.smooth.contains(&true));
        for dither in [0., 0.5, 1.] {
            let reference = super::super::remap(&pixels, w, h, &palette, dither, None);
            assert_eq!(reference, super::super::remap(&pixels, w, h, &palette, dither, Some(&maps)));
        }
    }

    #[test]
    fn blocks_match_independent_pixel_neighbourhoods() {
        for (w, h) in [(1, 1), (1, 11), (2, 3), (5, 17), (37, 69)] {
            let pixels: Vec<_> = (0..w * h).map(|i| RGBA::new((i % 7) as u8, (i / w * 2) as u8, (i / 5) as u8, 255)).collect();
            let colors: Vec<_> = pixels.iter().copied().map(to_color).collect();
            let contrast = contrast_map(&colors, w);
            let smooth = smooth_map(&contrast, w, h);
            for (i, c) in colors.iter().enumerate() {
                let (x, y) = (i % w, i / w);
                let mut edge = 0f32;
                let mut peak = 0f32;
                for yy in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                    for xx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                        let j = yy * w + xx;
                        if x.abs_diff(xx) + y.abs_diff(yy) == 1 {
                            edge = edge.max(distance(c, &colors[j]));
                        }
                        peak = peak.max(contrast[j]);
                    }
                }
                assert_eq!(contrast[i], edge.sqrt());
                assert_eq!(smooth[i], peak > 0. && peak <= FADE_FROM);
            }
        }
    }
}
