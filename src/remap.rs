//! Pixels onto a palette: serpentine Floyd–Steinberg damped where the image already has edges or
//! texture, at least half strength in smooth gradients, or the nearest entry where a variant asks
//! for no dithering; and neighbour smoothing (--rdo) afterwards.

use std::collections::HashMap;

use crate::color::{distance, to_color, Color, Nearest, DIM};
use crate::{par, RGBA};

/// Largest error (per coordinate) carried into a pixel by dithering: more gives smooth 3D renders
/// streaks and costs bytes (48 scored 2.4 points under libimagequant's remap at 256 colors).
const MAX_ERROR: f32 = 6.0;
/// Errors under this distance aren't diffused, which keeps flat areas clean (fewer bytes). Not in
/// smooth gradients (smooth_map): there it leaves flat islands, dithered only along their seams.
const DEAD_ZONE: f32 = 1.5;
/// Local contrast (largest distance to a 4-neighbour) where dithering starts to fade, and where it
/// is down to DAMPED_DITHER.
const FADE_FROM: f32 = 12.0;
const FADE_TO: f32 = 48.0;
const DAMPED_DITHER: f32 = 0.35;
/// Dithering runs in bands of this many rows, each starting with no error, so bands can run in
/// parallel and the result doesn't depend on the number of threads.
const BAND: usize = 64;
/// A translucent pixel is dithered when its alpha is within this of each 4-neighbour's: inside a
/// soft shadow or a cut-out whose "opaque" parts are 250-odd, not on an anti-aliased edge.
const ALPHA_STEP: u8 = 16;
/// The least dithering smooth gradients get, whatever the variant (smooth_map), and how far around
/// a pixel smooth_map looks. 0.75 is as even as TinyPNG's full dithering, but makes files 3–7%
/// bigger than this does (wide gradient backgrounds on web pages cost the most); the patches a 3D
/// emoji's shading showed at 0.5 came from DEAD_ZONE, not from the strength.
const SMOOTH_DITHER: f32 = 0.5;
const SMOOTH_RADIUS: usize = 2;

mod maps;
pub(crate) use maps::Prepared;

/// How much dithering a pixel of this contrast gets (1 = full): less where it differs strongly
/// from a neighbour, at edges (where diffused error makes halos) and in texture (which hides
/// banding anyway).
fn damping(contrast: f32) -> f32 {
    let t = ((contrast - FADE_FROM) / (FADE_TO - FADE_FROM)).clamp(0.0, 1.0);
    1.0 - t * (1.0 - DAMPED_DITHER)
}

/// Palette indices for `pixels`: serpentine Floyd–Steinberg diffusing a share of each error
/// (`dither`, at least SMOOTH_DITHER in smooth gradients; damped where contrast is high, capped at
/// MAX_ERROR) among the pixels `ditherable` picks, or the nearest entry where that share is 0.
pub fn remap(pixels: &[RGBA], w: usize, h: usize, palette: &[RGBA], dither: f32, prepared: Option<&Prepared>) -> Vec<u8> {
    let pal: Vec<Color> = palette.iter().map(|&c| to_color(c)).collect();
    let nearest = Nearest::new(&pal);
    let mut out = vec![0u8; pixels.len()];
    let local;
    let maps = match prepared {
        Some(maps) => maps,
        None => {
            local = Prepared::prepare(pixels, w, h, dither > 0.0);
            &local
        }
    };
    if dither <= 0.0 && !maps.smooth.contains(&true) {
        for (k, part) in par::chunked(pixels, |_, chunk| {
            let mut cache: HashMap<RGBA, u8> = HashMap::with_capacity(chunk.len());
            let mut last: Option<(RGBA, u8)> = None;
            chunk
                .iter()
                .map(|&p| {
                    let i = match last {
                        Some((q, i)) if q == p => i,
                        _ => *cache.entry(p).or_insert_with(|| nearest.find(&to_color(p), last.map(|l| l.1)).0),
                    };
                    last = Some((p, i));
                    i
                })
                .collect::<Vec<u8>>()
        })
        .into_iter()
        .enumerate()
        {
            out[k * par::CHUNK..k * par::CHUNK + part.len()].copy_from_slice(&part);
        }
        return out;
    }
    // Only opaque sources can share both backgrounds. With opaque entries too,
    // the error over both backgrounds is identical, including in gradients.
    if prepared.is_some() && maps.opaque && palette.iter().all(|p| p.a == 255) {
        diffuse::<3>(pixels, w, &pal, &nearest, maps, dither, &mut out);
    } else {
        diffuse::<DIM>(pixels, w, &pal, &nearest, maps, dither, &mut out);
    }
    out
}

// For opaque colors the six-term distance is the squared Euclidean
// distance in three dimensions. Use the GPU's conservative bounds only
// within their open balls. The hint and visit order still decide ties.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn bounded_pick([first, second]: [u32; 2], c: &Color, want: &Color, pal: &[Color]) -> Option<(u8, f32)> {
    let (a, b) = (first as u8, second as u8);
    let shift = distance(c, want);
    if a == u8::MAX || shift >= f32::from_bits(second & !255) {
        return None;
    }
    let da = distance(want, &pal[a as usize]);
    if shift < f32::from_bits(first & !255) {
        return Some((a, da));
    }
    let db = distance(want, &pal[b as usize]);
    // Also leave near ties to the original search. This gap implies
    // more than 0.002 in unsquared distance even after rounding.
    if (da - db).abs() <= 0.002 * (1. + da + db) {
        return None;
    }
    Some(if da < db { (a, da) } else { (b, db) })
}

fn diffuse<const N: usize>(pixels: &[RGBA], w: usize, pal: &[Color], nearest: &Nearest, maps: &Prepared, dither: f32, out: &mut [u8]) {
    let Prepared { src, contrast, smooth, dithered, bands, .. } = maps;
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let neighbors = if N == 3 && dither == 0. && (3..=256).contains(&pal.len()) && src.len() >= crate::gpu::Source::MIN_PIXELS {
        maps.lookup.as_ref().and_then(|lookup| lookup.lock().ok()?.neighbors(pal).ok())
    } else {
        None
    };
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let picks = if let Some(pairs) = &neighbors {
        Some(pairs.iter().map(|pair| pair[0] as u8).collect::<Vec<_>>())
    } else if N == 3 && dither == 0. && (2..=256).contains(&pal.len()) {
        maps.lookup.as_ref().and_then(|lookup| lookup.lock().ok()?.lookup(pal))
    } else {
        None
    };
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    let picks: Option<Vec<u8>> = None;
    let find = |c: &Color, hint| if N == 3 { nearest.find_opaque(c, hint) } else { nearest.find(c, hint) };
    let top = 255.0;
    par::fill(out, BAND * w, |offset, band| {
        let y0 = offset / w;
        let (ids, colors) = bands.get(y0 / BAND).map_or((&[][..], 0), |b| (b.ids.as_slice(), b.colors));
        let mut table = vec![(256u16, 0f32); colors];
        let capacity = if table.is_empty() && dither == 0. { band.len().min(par::CHUNK) } else { 0 };
        let mut exact = HashMap::with_capacity(capacity);
        let mut err = vec![[0f32; N]; (w + 2) * 2];
        let mut hint = None;
        for y in y0..y0 + band.len() / w {
            let (cur, next) = ((y % 2) * (w + 2), ((y + 1) % 2) * (w + 2));
            err[next..next + w + 2].fill([0.0; N]);
            let ltr = y % 2 == 0;
            for i in 0..w {
                let x = if ltr { i } else { w - 1 - i };
                let k = y * w + x;
                // A unique GPU pick needs neither distance nor a band cache
                // entry if no error arrives or leaves. Keep the next hint.
                if let Some(picks) = &picks {
                    if !smooth[k] && err[cur + x + 1] == [0.; N] {
                        let j = picks[maps.histogram_ids[k] as usize];
                        if j != u8::MAX {
                            hint = Some(j);
                            band[k - offset] = j;
                            continue;
                        }
                    }
                }
                let c = src[k];
                if N == DIM && !dithered[k] {
                    band[k - offset] = find(&c, hint).0;
                    continue;
                }
                let e = err[cur + x + 1];
                let (want, (j, d)) = if e == [0.0; N] {
                    let hit = if table.is_empty() {
                        *exact.entry(pixels[k]).or_insert_with(|| find(&c, hint))
                    } else {
                        let entry = &mut table[ids[k - offset] as usize];
                        if entry.0 == 256 {
                            // Only unmodified pixels can use the histogram. A tie or
                            // index 255 must honor the original hint and visit order.
                            let precomputed = picks.as_ref().map(|v| v[maps.histogram_ids[k] as usize]).filter(|&i| i != 255);
                            let (i, d) = precomputed.map_or_else(|| find(&c, hint), |i| (i, distance(&c, &pal[i as usize])));
                            *entry = (i as u16, d);
                        }
                        (entry.0 as u8, entry.1)
                    };
                    (c, hit)
                } else {
                    let mut want: Color = std::array::from_fn(|ch| c[ch] + e[ch % N].clamp(-MAX_ERROR, MAX_ERROR));
                    want[0] = want[0].clamp(0.0, top);
                    want[3] = want[3].clamp(0.0, top);
                    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                    let pick = neighbors.as_ref().and_then(|pairs| bounded_pick(pairs[maps.histogram_ids[k] as usize], &c, &want, pal));
                    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
                    let pick = None;
                    (want, pick.unwrap_or_else(|| find(&want, hint)))
                };
                hint = Some(j);
                band[k - offset] = j;
                if !smooth[k] && (dither == 0.0 || d < DEAD_ZONE * DEAD_ZONE) {
                    continue;
                }
                let strength = if smooth[k] { dither.max(SMOOTH_DITHER) } else { dither * damping(contrast[k]) };
                let q: [f32; N] = std::array::from_fn(|ch| (want[ch] - pal[j as usize][ch]) * strength);
                let (fwd, back): (isize, isize) = if ltr { (1, -1) } else { (-1, 1) };
                let at = |dx: isize| (x as isize + 1 + dx) as usize;
                for ch in 0..N {
                    err[cur + at(fwd)][ch] += q[ch] * 7.0 / 16.0;
                    err[next + at(back)][ch] += q[ch] * 3.0 / 16.0;
                    err[next + at(0)][ch] += q[ch] * 5.0 / 16.0;
                    err[next + at(fwd)][ch] += q[ch] * 1.0 / 16.0;
                }
            }
        }
    });
}

/// Distance between two colors as seen over any background: alpha, and color premultiplied by alpha.
fn premultiplied_distance(p: RGBA, q: RGBA) -> u32 {
    let pre = |c: u8, a: u8| c as u32 * a as u32 / 255;
    [pre(p.r, p.a).abs_diff(pre(q.r, q.a)), pre(p.g, p.a).abs_diff(pre(q.g, q.a)), pre(p.b, p.a).abs_diff(pre(q.b, q.a)), (p.a as u32).abs_diff(q.a as u32)]
        .into_iter()
        .max()
        .unwrap()
}

/// See --rdo: switch pixels to a neighbour's palette entry when it costs at most `delta` in accuracy.
pub fn prefer_neighbours(pixels: &[RGBA], palette: &[RGBA], indices: &mut [u8], w: usize, delta: u32) {
    if pixels.iter().all(|p| p.a == 255) && palette.iter().all(|p| p.a == 255) {
        smooth_indices(pixels, palette, indices, w, delta, |p, q| u32::from(p.r.abs_diff(q.r).max(p.g.abs_diff(q.g)).max(p.b.abs_diff(q.b))));
    } else {
        smooth_indices(pixels, palette, indices, w, delta, premultiplied_distance);
    }
}

fn smooth_indices(pixels: &[RGBA], palette: &[RGBA], indices: &mut [u8], w: usize, delta: u32, difference: impl Fn(RGBA, RGBA) -> u32) {
    for start in (0..indices.len()).step_by(w) {
        for k in start..(start + w).min(indices.len()) {
            let current = indices[k];
            let left = (k > start).then(|| indices[k - 1]);
            let above = (start > 0).then(|| indices[k - w]);
            if left == Some(current) || above == Some(current) {
                continue;
            }
            let rank = |i: u8| (difference(pixels[k], palette[i as usize]), i);
            let best = match (left, above) {
                (Some(a), Some(b)) => rank(a).min(rank(b)),
                (Some(a), _) | (_, Some(a)) => rank(a),
                _ => continue,
            };
            if best.0 <= difference(pixels[k], palette[current as usize]) + delta {
                indices[k] = best.1;
            }
        }
    }
}
