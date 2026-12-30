//! Deterministic color counts and conversion to weighted Oklab entries.
use super::{to_color, Color, Entry, DIM, MAX_ENTRIES};
use crate::{par, RGBA};
use std::collections::HashMap;

/// Distinct colors (fully transparent ones as one) with their total weight.
pub(super) fn histogram(pixels: &[RGBA], weights: Option<&[u8]>) -> Vec<(RGBA, f32)> {
    if (4096..=par::WORKING_PIXELS).contains(&pixels.len()) && pixels.iter().all(|p| p.a == 255) {
        return rgb_counts(pixels, weights);
    }
    // Plain counts are whole numbers, which f32 holds exactly below 2^24: with fewer pixels than
    // that the order they add up in can't change them, so parts of the image are counted in
    // parallel and merged. Weighted counts keep their one pass, in pixel order, as do builds
    // without threads.
    let counts = if cfg!(feature = "parallel") && weights.is_none() && pixels.len() < 1 << 24 {
        let mut counts: HashMap<RGBA, f32> = HashMap::with_capacity(pixels.len().min(32_768));
        for part in par::split(pixels, 16, |part| counted(part, None)) {
            for (c, n) in part {
                *counts.entry(c).or_default() += n;
            }
        }
        counts
    } else {
        counted(pixels, weights)
    };
    counts.into_iter().filter(|&(_, n)| n > 0.0).collect()
}

/// `histogram`'s counting: runs of one color add up first, then go into the map.
fn counted(pixels: &[RGBA], weights: Option<&[u8]>) -> HashMap<RGBA, f32> {
    let mut counts: HashMap<RGBA, f32> = HashMap::with_capacity(pixels.len().min(32_768));
    let mut run: Option<(RGBA, f32)> = None;
    for (k, &p) in pixels.iter().enumerate() {
        let p = if p.a == 0 { RGBA::new(0, 0, 0, 0) } else { p };
        let w = weights.map_or(1.0, |m| m[k] as f32);
        match &mut run {
            Some((c, n)) if *c == p => *n += w,
            _ => {
                if let Some((c, n)) = run.replace((p, w)) {
                    *counts.entry(c).or_default() += n;
                }
            }
        }
    }
    if let Some((c, n)) = run {
        *counts.entry(c).or_default() += n;
    }
    counts
}

/// Sort opaque runs by RGB. A stable sort keeps the original accumulation
/// order even when a weighted count exceeds the exact integer range of f32.
fn rgb_counts(pixels: &[RGBA], weights: Option<&[u8]>) -> Vec<(RGBA, f32)> {
    let mut runs = Vec::with_capacity(pixels.len());
    for (i, &pixel) in pixels.iter().enumerate() {
        let w = weights.map_or(1., |ws| ws[i] as f32);
        match runs.last_mut() {
            Some((p, n)) if *p == pixel => *n += w,
            _ => runs.push((pixel, w)),
        }
    }
    radix_sort(&mut runs, &[8, 16, 24]);
    let mut used = 0;
    for i in 0..runs.len() {
        let (p, w) = runs[i];
        if used > 0 && runs[used - 1].0 == p {
            runs[used - 1].1 += w;
        } else if w > 0. {
            runs[used] = (p, w);
            used += 1;
        }
    }
    runs.truncate(used);
    runs
}

/// The color with `shift` low bits dropped from r, g and b (alpha kept: opaque and translucent
/// pixels are remapped differently).
fn packed(c: &RGBA, shift: u8) -> u32 {
    u32::from_be_bytes([c.r >> shift, c.g >> shift, c.b >> shift, c.a])
}

/// Histogram keys are unique. A stable pass per byte produces the same order as packed(c, 0).
pub(super) fn sort_counts(counts: &mut Vec<(RGBA, f32)>) {
    if counts.is_sorted_by_key(|(p, _)| packed(p, 0)) {
        return;
    }
    if !(4096..=MAX_ENTRIES).contains(&counts.len()) {
        counts.sort_unstable_by_key(|(c, _)| packed(c, 0));
        return;
    }
    radix_sort(counts, &[0, 8, 16, 24]);
}

/// Map opaque pixels to their sorted histogram positions. At most half the
/// slots are occupied. Bound linear probing even for a collision-heavy image:
/// any key that didn't fit is still in the sorted histogram.
pub(super) fn pixel_ids(pixels: &[RGBA], counts: &[(RGBA, f32)]) -> Vec<u32> {
    const PROBES: usize = 64;
    let size = (counts.len() * 2).next_power_of_two();
    let mask = size - 1;
    let start = |k: u32| {
        let k = (k ^ (k >> 16)).wrapping_mul(0x7feb_352d);
        ((k ^ (k >> 15)).wrapping_mul(0x846c_a68b) as usize) & mask
    };
    // Zero is never an opaque RGBA key.
    let key = |p: &RGBA| u32::from_le_bytes([p.r, p.g, p.b, p.a]);
    let mut slots = vec![(0, 0); size];
    for (id, (pixel, _)) in counts.iter().enumerate() {
        let k = key(pixel);
        let i = start(k);
        for step in 0..PROBES {
            let slot = &mut slots[(i + step) & mask];
            if slot.0 == 0 {
                *slot = (k, id as u32);
                break;
            }
        }
    }
    let lookup = |pixel: &RGBA| {
        let k = key(pixel);
        let i = start(k);
        for step in 0..PROBES {
            let (found, id) = slots[(i + step) & mask];
            if found == k {
                return id;
            }
        }
        counts.binary_search_by_key(&packed(pixel, 0), |(p, _)| packed(p, 0)).expect("pixel in source histogram") as u32
    };
    let mut ids = vec![0; pixels.len()];
    par::fill(&mut ids, 8192, |start, part| {
        for (dst, pixel) in part.iter_mut().zip(&pixels[start..]) {
            *dst = lookup(pixel);
        }
    });
    ids
}

fn radix_sort(counts: &mut Vec<(RGBA, f32)>, shifts: &[u8]) {
    let mut scratch = counts.clone();
    for &shift in shifts {
        let byte = |c: &RGBA| ((packed(c, 0) >> shift) & 255u32) as usize;
        let mut pos = [0; 256];
        for (c, _) in counts.iter() {
            pos[byte(c)] += 1;
        }
        let mut total = 0;
        for n in &mut pos {
            (total, *n) = (total + *n, total);
        }
        for item in counts.iter() {
            let i = &mut pos[byte(&item.0)];
            scratch[*i] = *item;
            *i += 1;
        }
        std::mem::swap(counts, &mut scratch);
    }
}

pub(super) fn convert_counts(counts: &[(RGBA, f32)]) -> Vec<Entry> {
    let mut result = vec![([0.; DIM], 0.); counts.len()];
    par::fill(&mut result, 1024, |start, chunk| {
        for (entry, &(pixel, weight)) in chunk.iter_mut().zip(&counts[start..]) {
            *entry = (to_color(pixel), weight);
        }
    });
    result
}

/// Histogram counts as palette-building entries, in a fixed order; past MAX_ENTRIES, merged by
/// dropping as few low bits as gets them under it.
pub(super) fn entries(mut counts: Vec<(RGBA, f32)>) -> Vec<(Color, f32)> {
    sort_counts(&mut counts);
    if counts.len() <= MAX_ENTRIES {
        return convert_counts(&counts);
    }
    let shift = (1..8)
        .find(|&s| {
            let mut groups: Vec<u32> = counts.iter().map(|(c, _)| packed(c, s)).collect();
            groups.sort_unstable();
            groups.dedup();
            groups.len() <= MAX_ENTRIES
        })
        .unwrap_or(8);
    let mut merged: Vec<(u32, [f64; DIM], f64)> = Vec::new();
    for (c, n) in counts.iter().map(|&(c, n)| (c, n as f64)) {
        let group = if shift < 8 { packed(&c, shift) } else { 0 };
        let color = to_color(c);
        match merged.binary_search_by_key(&group, |m| m.0) {
            Ok(i) => {
                for k in 0..DIM {
                    merged[i].1[k] += n * color[k] as f64;
                }
                merged[i].2 += n;
            }
            Err(i) => merged.insert(i, (group, color.map(|v| n * v as f64), n)),
        }
    }
    merged.into_iter().map(|(_, sum, n)| (sum.map(|v| (v / n) as f32), n as f32)).collect()
}
