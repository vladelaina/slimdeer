//! Conservative checks for automatic WebP quality. A false positive can
//! change the target, so ambiguous images take the ordinary palette search.
use super::{codec, riff_chunks, Lossy, PALETTE_REACH};
use crate::{Settings, RGBA};

const SAMPLES: usize = 8192;
const GRID: usize = 8;
const SIDE: usize = 16;

pub(super) struct PaletteCheck<'a> {
    image: &'a codec::Bitmap,
    detail: Detail,
}

enum Detail {
    Photo,
    Mixed,
    Sparse,
}

fn contrast(a: RGBA, b: RGBA) -> u8 {
    a.r.abs_diff(b.r).max(a.g.abs_diff(b.g)).max(a.b.abs_diff(b.b))
}

// Added noise can make even a simple tiled palette look like a photograph.
// Look for strong edges sharing a grid line offset, allowing a few outliers.
fn grid_aligned(edges: &[usize]) -> bool {
    if edges.len() < 96 {
        return false;
    }
    // A composite grid spacing also aligns along each of its prime factors.
    for spacing in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
        let mut counts = [0; 31];
        for &position in edges {
            counts[position % spacing] += 1;
        }
        if counts[..spacing].iter().any(|&count| count * 10 >= edges.len() * 9) {
            return true;
        }
    }
    false
}

impl<'a> PaletteCheck<'a> {
    /// Repeated edges and gradients can have thousands of exact RGB values.
    /// Count coarse colors too, and require variation in both directions.
    pub fn new(image: &'a codec::Bitmap, settings: &Settings) -> Option<Self> {
        let options = settings.webp;
        if !options.fast
            || settings.target.is_some()
            || options.reference_quality != Some(70)
            || options.slow_lossless_level.is_some()
            || settings.variants != crate::search::DEFAULT_VARIANTS
            || settings.preview_pixels != crate::PREVIEW_PIXELS
        {
            return None;
        }
        let (pixels, width, height) = (&image.pixels, image.width, image.height);
        if width.min(height) < GRID * SIDE || pixels.iter().any(|p| p.a != 255) {
            return None;
        }
        let mut colors = std::collections::HashSet::with_capacity(SAMPLES);
        let mut bins = [false; 4096];
        let (mut x_edges, mut y_edges) = (Vec::new(), Vec::new());
        let (mut changes, mut texture, mut moderate) = (0, 0, 0);
        let stride = pixels.len() / SAMPLES;
        for sample in 0..SAMPLES {
            // Jitter within each interval. A fixed stride can always hit
            // the same column of a tiled pattern or even miss entire edges.
            let offset = (((sample as u64 * 0x9e37_79b1) & 0xffff) * stride as u64) >> 16;
            let i = ((sample as u64 * pixels.len() as u64 / SAMPLES as u64) + offset) as usize;
            let p = pixels[i];
            colors.insert(p);
            let bin = ((p.r as usize >> 4) << 8) | ((p.g as usize >> 4) << 4) | (p.b as usize >> 4);
            bins[bin] = true;
            if !(i + 1).is_multiple_of(width) && i + width < pixels.len() {
                let dx = contrast(p, pixels[i + 1]);
                let dy = contrast(p, pixels[i + width]);
                if dx >= 24 {
                    x_edges.push(i % width);
                }
                if dy >= 24 {
                    y_edges.push(i / width);
                }
                changes += usize::from(dx >= 2);
                texture += usize::from(dx >= 4 && dy >= 4);
                // Discount both small fluctuations inside painted areas
                // and the large jumps at their boundaries.
                let mid = |d| (11..=48).contains(&d);
                moderate += usize::from(mid(dx) && mid(dy));
            }
        }
        let groups = bins.iter().filter(|&&used| used).count();
        if changes * 5 < SAMPLES || texture < SAMPLES / 256 || grid_aligned(&x_edges) || grid_aligned(&y_edges) {
            return None;
        }
        let detail = if moderate >= SAMPLES / 20 && groups >= 128 && colors.len() >= 3 * SAMPLES / 8 {
            Detail::Photo
        } else if colors.len() < SAMPLES / 2 {
            return None;
        } else if moderate < SAMPLES / 128 {
            // A noisy grid can have thousands of colors but almost no
            // intermediate edges. Only allow smooth, varied tones here.
            if groups < 192 || colors.len() < 7 * SAMPLES / 8 || !gradual_tones(image) {
                return None;
            }
            Detail::Sparse
        } else if texture < SAMPLES / 16 || groups < 192 {
            Detail::Sparse
        } else {
            Detail::Mixed
        };
        Some(Self { image, detail })
    }

    /// A small source payload or compressible spatial structure is evidence
    /// that a palette (or even the original pixels) might beat the Q70 probe.
    /// Ignore metadata when comparing sizes. For the spatial check compress
    /// 64 patches of six-bit luma, preserving adjacency inside each patch.
    /// The scaled estimate is a heuristic, never a bound on WebP file size.
    pub fn can_skip(&self, input: &[u8], probe: &Lossy) -> bool {
        let image = self.image;
        if !probe.score.is_finite() || probe.score < 70.0 {
            return false;
        }
        let payload: usize = if super::is_webp(input) {
            riff_chunks(input).filter(|(kind, _)| matches!(kind, b"VP8 " | b"VP8L")).map(|(_, data)| data.len()).sum()
        } else {
            codec::chunks(&input[8..]).filter(|(kind, _)| kind == b"IDAT").map(|(_, data)| data.len()).sum()
        };
        // Smooth or nearly flat regions can compress much better than their
        // pixel noise suggests. Require a larger margin on both estimates.
        let (source_ratio, patch_ratio) = match self.detail {
            Detail::Photo => (1.75, 2.5),
            Detail::Mixed => (2.0, PALETTE_REACH),
            Detail::Sparse => (8.0, 2.0 * PALETTE_REACH),
        };
        if payload as f64 <= probe.size as f64 * source_ratio {
            return false;
        }

        let mut sample = Vec::with_capacity(GRID * GRID * SIDE * SIDE);
        let origin = |cell, len| (2 * cell + 1) * len / (2 * GRID) - SIDE / 2;
        for row in 0..GRID {
            let top = origin(row, image.height);
            for col in 0..GRID {
                let left = origin(col, image.width);
                for y in top..top + SIDE {
                    let start = y * image.width + left;
                    for p in &image.pixels[start..start + SIDE] {
                        sample.push(((p.r as u16 + 2 * p.g as u16 + p.b as u16) >> 4) as u8);
                    }
                }
            }
        }
        let bytes = miniz_oxide::deflate::compress_to_vec(&sample, 1).len();
        let estimate = bytes as f64 * image.pixels.len() as f64 / sample.len() as f64;
        estimate > patch_ratio * probe.size as f64
    }
}

// Compare adjacent 4x4 means, which suppress independent per-pixel noise
// but preserve the slope of a gradient. Test both axes in each patch.
fn gradual_tones(image: &codec::Bitmap) -> bool {
    let mean = |x: usize, y: usize| {
        let (mut r, mut g, mut b) = (0u16, 0u16, 0u16);
        for row in y..y + 4 {
            let start = row * image.width + x;
            for p in &image.pixels[start..start + 4] {
                r += p.r as u16;
                g += p.g as u16;
                b += p.b as u16;
            }
        }
        RGBA::new((r / 16) as u8, (g / 16) as u8, (b / 16) as u8, 255)
    };
    let mut gradual = 0;
    for row in 0..GRID {
        let y = (2 * row + 1) * image.height / (2 * GRID) - 4;
        for col in 0..GRID {
            let x = (2 * col + 1) * image.width / (2 * GRID) - 4;
            let here = mean(x, y);
            let smooth = |other| (2..=32).contains(&contrast(here, other));
            gradual += usize::from(smooth(mean(x + 4, y)) && smooth(mean(x, y + 4)));
        }
    }
    gradual >= GRID * GRID / 4
}

#[cfg(test)]
mod tests {
    use super::grid_aligned;

    #[test]
    fn edge_grid_allows_cropping_and_noise_but_needs_repeated_evidence() {
        let mut edges: Vec<_> = (0..128).map(|i| 5 + 9 * (i % 40)).collect();
        assert!(!grid_aligned(&edges[..12]));
        edges.extend(0..10);
        assert!(grid_aligned(&edges));
        assert!(!grid_aligned(&(0..128).collect::<Vec<_>>()));
    }
}
