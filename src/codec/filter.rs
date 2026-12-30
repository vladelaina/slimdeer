//! PNG scanline prediction and ordered selection of the smallest IDAT.
use miniz_oxide::deflate::compress_to_vec_zlib;

#[derive(Clone, Copy)]
enum Strategy {
    Fixed(u8), // the same PNG filter type on every row
    Adaptive,  // per row, the filter with the smallest sum of absolute (signed) bytes
}

/// The filter strategy that deflates smallest at miniz level 4. No harder pass: the final file is
/// recompressed by `optimize` anyway.
pub(crate) fn best_idat(rows: &[Vec<u8>], bpp: usize) -> Vec<u8> {
    best(rows, bpp, false)
}

pub(super) fn palette_idat(rows: &[Vec<u8>], final_image: bool) -> Vec<u8> {
    best(rows, 1, final_image)
}

pub(super) fn unfiltered(rows: &[Vec<u8>]) -> Vec<u8> {
    filter_rows(rows, 1, Strategy::Fixed(0), false)
}

fn best(rows: &[Vec<u8>], bpp: usize, final_image: bool) -> Vec<u8> {
    let strategies = [Strategy::Fixed(0), Strategy::Fixed(1), Strategy::Fixed(2), Strategy::Fixed(4), Strategy::Adaptive];
    let encode = |&s: &Strategy| compress_to_vec_zlib(&filter_rows(rows, bpp, s, final_image), 4);
    // Keep strategy order for equal-length files and bound concurrent deflate buffers.
    if cfg!(feature = "parallel") && (8_192..=crate::par::WORKING_PIXELS).contains(&(rows.len() * rows.first().map_or(0, Vec::len))) {
        crate::par::map(&strategies, encode).into_iter().min_by_key(Vec::len).unwrap()
    } else {
        strategies.iter().map(encode).min_by_key(Vec::len).unwrap()
    }
}

fn filter_rows(rows: &[Vec<u8>], bpp: usize, strategy: Strategy, final_image: bool) -> Vec<u8> {
    let width = rows.first().map_or(0, Vec::len);
    let stride = width + 1;
    let zero = vec![0; width];
    let mut out = vec![0u8; stride * rows.len()];
    let fill = |offset: usize, block: &mut [u8]| {
        let mut scratch = Vec::with_capacity(width);
        for (j, dst) in block.chunks_exact_mut(stride).enumerate() {
            let y = offset / stride + j;
            let prev = if y == 0 { &zero } else { &rows[y - 1] };
            match strategy {
                Strategy::Fixed(kind) => {
                    apply(kind, &rows[y], prev, bpp, final_image, &mut scratch);
                    dst[0] = kind;
                    dst[1..].copy_from_slice(&scratch);
                }
                Strategy::Adaptive => {
                    let mut best = u64::MAX;
                    for kind in 0..5 {
                        apply(kind, &rows[y], prev, bpp, final_image, &mut scratch);
                        let cost = scratch.iter().map(|&b| (b as i8).unsigned_abs() as u64).sum::<u64>();
                        if cost < best {
                            best = cost;
                            dst[0] = kind;
                            dst[1..].copy_from_slice(&scratch);
                        }
                    }
                }
            }
        }
    };
    // The previous row is always the original, even at a block boundary.
    if final_image && matches!(strategy, Strategy::Adaptive) && rows.len() >= 32 && (8192..=crate::par::WORKING_PIXELS).contains(&(rows.len() * width)) {
        crate::par::fill(&mut out, 32 * stride, fill);
    } else {
        fill(0, &mut out);
    }
    out
}

fn apply(kind: u8, row: &[u8], prev: &[u8], bpp: usize, final_image: bool, out: &mut Vec<u8>) {
    out.clear();
    match kind {
        0 => return out.extend_from_slice(row),
        1 => {
            out.extend_from_slice(&row[..bpp.min(row.len())]);
            out.extend(row.iter().skip(bpp).zip(row).map(|(a, b)| a.wrapping_sub(*b)));
            return;
        }
        2 => return out.extend(row.iter().zip(prev).map(|(a, b)| a.wrapping_sub(*b))),
        _ => {}
    }
    if final_image && bpp == 1 && !row.is_empty() {
        out.resize(row.len(), 0);
        out[0] = row[0].wrapping_sub(if kind == 3 { prev[0] / 2 } else { prev[0] });
        if kind == 3 {
            for i in 1..row.len() {
                out[i] = row[i].wrapping_sub(((row[i - 1] as u16 + prev[i] as u16) / 2) as u8);
            }
        } else {
            for i in 1..row.len() {
                let (a, b, c) = (row[i - 1], prev[i], prev[i - 1]);
                let (da, db) = (b as i16 - c as i16, a as i16 - c as i16);
                let (pa, pb, pc) = (da.abs(), db.abs(), (da + db).abs());
                // Keep Paeth's left, above, upper-left tie priority.
                let ab = if pa <= pb { a } else { b };
                out[i] = row[i].wrapping_sub(if pa.min(pb) <= pc { ab } else { c });
            }
        }
        return;
    }
    for i in 0..row.len() {
        let (a, b) = (if i >= bpp { row[i - bpp] } else { 0 }, prev[i]);
        let c = if i >= bpp { prev[i - bpp] } else { 0 };
        let predicted = if kind == 3 { ((a as u16 + b as u16) / 2) as u8 } else { paeth(a, b, c) };
        out.push(row[i].wrapping_sub(predicted));
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn final_filters_match_candidate_filters_at_block_edges() {
        // Include the first pixel, first row, partial block and Paeth ties.
        for (w, h) in [(1, 1), (17, 3), (259, 65)] {
            let rows: Vec<Vec<u8>> = (0..h).map(|y| (0..w).map(|x| ((x * x + 31 * y + x * y) % 256) as u8).collect()).collect();
            for strategy in [Strategy::Fixed(3), Strategy::Fixed(4), Strategy::Adaptive] {
                assert_eq!(filter_rows(&rows, 1, strategy, true), filter_rows(&rows, 1, strategy, false));
            }
            assert_eq!(palette_idat(&rows, true), palette_idat(&rows, false));
        }
    }
}
