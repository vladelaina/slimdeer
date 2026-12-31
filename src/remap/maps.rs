//! Source maps shared by the remapping passes on a single pixel grid.
use super::{distance, par, to_color, Color, ALPHA_STEP, BAND, DIM, FADE_FROM, RGBA, SMOOTH_RADIUS};
use std::collections::HashMap;

/// Source-only maps used both by the feedback pass and by every dither level.
/// The caller caps the number of pixels eligible for reuse.
pub(crate) struct Prepared {
    pub(super) opaque: bool,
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
    // Use a band number to reuse one dense table without clearing it.
    // First occurrence still assigns local IDs in pixel order.
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    fn indexed(ids: &[u32], w: usize, count: usize) -> Vec<Self> {
        let mut slots = vec![(u32::MAX, 0u32); count];
        ids.chunks(BAND * w)
            .enumerate()
            .map(|(band, part)| {
                let mut colors = 0;
                let ids = part
                    .iter()
                    .map(|&id| {
                        let slot = &mut slots[id as usize];
                        if slot.0 != band as u32 {
                            *slot = (band as u32, colors as u32);
                            colors += 1;
                        }
                        slot.1
                    })
                    .collect();
                Self { ids, colors }
            })
            .collect()
    }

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
        maps.opaque = pixels.iter().all(|p| p.a == 255);
        maps.with_bands(pixels, w)
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(crate) fn indexed(w: usize, h: usize, entries: &[(Color, f32)], ids: Vec<u32>, source: &crate::gpu::Source) -> Option<Self> {
        let (device, (src, bands)) = par::join(
            || {
                let lookup = crate::gpu::Assignments::new(entries).ok()?;
                let (contrast, smooth) = source.maps(&lookup, w, h, SMOOTH_RADIUS, FADE_FROM).ok()?;
                Some((lookup, contrast, smooth))
            },
            || {
                let mut src = vec![[0.; DIM]; w * h];
                par::fill(&mut src, 8192, |offset, chunk| {
                    for (p, &id) in chunk.iter_mut().zip(&ids[offset..]) {
                        *p = entries[id as usize].0;
                    }
                });
                (src, Band::indexed(&ids, w, entries.len()))
            },
        );
        let (lookup, contrast, smooth) = device?;
        Some(Self { opaque: true, src, histogram_ids: ids, lookup: Some(std::sync::Mutex::new(lookup)), contrast, smooth, dithered: vec![true; w * h], bands })
    }

    fn with_bands(mut self, pixels: &[RGBA], w: usize) -> Self {
        let bands: Vec<_> = pixels.chunks(BAND * w).collect();
        self.bands = par::map(&bands, |part| {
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
        self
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
            // Single-use maps always diffuse over both backgrounds.
            opaque: false,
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
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    #[ignore = "requires an OpenCL GPU"]
    fn indexed_maps_and_dither_match_host_including_ties() {
        let (w, h) = (521, 235);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                if i / w < 128 {
                    let x = (i % w / 3) as u8;
                    RGBA::new(40 + x, 90 + (i / w) as u8, 200 - x, 255)
                } else {
                    RGBA::new(i as u8, (i >> 8) as u8, (i * 31) as u8, 255)
                }
            })
            .collect();
        let cpu = Prepared::new(&pixels, w, h);
        let grid = crate::gpu::Source::histogram(&pixels, 1 << 18).unwrap();
        let entries: Vec<_> = grid.counts.iter().map(|&(p, w)| (to_color(p), w)).collect();
        let gpu = Prepared::indexed(w, h, &entries, grid.ids, &grid.source).unwrap();
        assert!(cpu.smooth.contains(&true) && cpu.smooth.contains(&false));
        assert!(cpu.src == gpu.src && cpu.smooth == gpu.smooth && cpu.dithered == gpu.dithered);
        assert!(cpu.contrast.iter().map(|v| v.to_bits()).eq(gpu.contrast.iter().map(|v| v.to_bits())));
        assert_eq!(cpu.bands.len(), gpu.bands.len());
        assert!(cpu.bands.iter().zip(&gpu.bands).all(|(a, b)| a.ids == b.ids && a.colors == b.colors));
        for size in [3, 23, 256] {
            let mut palette: Vec<_> = (0..size).map(|i| pixels[i * pixels.len() / size]).collect();
            palette[1] = palette[0];
            for dither in [0., 0.5, 1.] {
                let run = |maps: &Prepared| super::super::remap(&pixels, w, h, &palette, dither, Some(maps));
                assert!(run(&cpu) == run(&gpu), "palette {size}, dither {dither}");
            }
        }
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    #[test]
    #[ignore = "requires an OpenCL GPU"]
    fn two_neighbor_bounds_preserve_the_exact_winner() {
        let color = |x: f32| [x, 0., 0., x, 0., 0.];
        let palette = [color(0.), color(4.), color(16.)];
        let mut lookup = crate::gpu::Assignments::new(&[(color(1.), 1.), (color(2.), 1.)]).unwrap();
        let pairs = lookup.neighbors(&palette).unwrap();
        let pick = |i: usize, x| super::super::bounded_pick(pairs[i], &color(i as f32 + 1.), &color(x), &palette);
        assert_eq!(pick(0, 1.5), Some((0, 2.25)));
        assert_eq!(pick(0, 3.), Some((1, 1.)));
        assert_eq!(pick(0, 2.), None);
        assert_eq!(pick(0, 2.00001), None);
        assert_eq!(pick(0, 8.), None);
        assert_eq!(pick(1, 3.), None);
        let mut last = [color(20.); 256];
        last[255] = color(1.);
        let pairs = lookup.neighbors(&last).unwrap();
        assert_eq!(pairs[0][0] as u8, u8::MAX);
        assert_eq!(super::super::bounded_pick(pairs[0], &color(1.), &color(1.5), &last), None);
    }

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
    fn cached_transparency_keeps_both_backgrounds_for_opaque_and_alpha_palettes() {
        let (w, h) = (149, 137);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let alpha = if x < 10 {
                    0
                } else if x > 128 {
                    255
                } else {
                    (2 * x - 10) as u8
                };
                RGBA::new(x as u8, y as u8, (x + y) as u8, alpha)
            })
            .collect();
        let maps = Prepared::new(&pixels, w, h);
        assert!(!maps.opaque);
        assert!(maps.dithered.contains(&false) && maps.dithered.contains(&true));
        let mut palette: Vec<_> = pixels.iter().step_by(487).copied().collect();
        for opaque in [false, true] {
            if opaque {
                for p in &mut palette {
                    p.a = 255;
                }
            }
            for dither in [0., 0.5, 1.] {
                let run = |maps| super::super::remap(&pixels, w, h, &palette, dither, maps);
                assert!(run(None) == run(Some(&maps)), "opaque={opaque} dither={dither}");
            }
        }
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
