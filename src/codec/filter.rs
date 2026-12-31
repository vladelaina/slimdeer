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

pub(super) fn palette_idat(rows: &[Vec<u8>]) -> Vec<u8> {
    best(rows, 1, true)
}

pub(super) fn unfiltered(rows: &[Vec<u8>]) -> Vec<u8> {
    filter_rows(rows, 1, Strategy::Fixed(0), false)
}

fn best(rows: &[Vec<u8>], bpp: usize, palette: bool) -> Vec<u8> {
    let strategies = [Strategy::Fixed(0), Strategy::Fixed(1), Strategy::Fixed(2), Strategy::Fixed(4), Strategy::Adaptive];
    let encode = |&s: &Strategy| compress_to_vec_zlib(&filter_rows(rows, bpp, s, palette), 4);
    // Keep strategy order for equal-length files and bound concurrent deflate buffers.
    if cfg!(feature = "parallel") && (8_192..=crate::par::WORKING_PIXELS).contains(&(rows.len() * rows.first().map_or(0, Vec::len))) {
        crate::par::map(&strategies, encode).into_iter().min_by_key(Vec::len).unwrap()
    } else {
        strategies.iter().map(encode).min_by_key(Vec::len).unwrap()
    }
}

fn filter_rows(rows: &[Vec<u8>], bpp: usize, strategy: Strategy, palette: bool) -> Vec<u8> {
    let width = rows.first().map_or(0, Vec::len);
    let stride = width + 1;
    let zero = vec![0; width];
    let mut out = vec![0u8; stride * rows.len()];
    let fill = |offset: usize, block: &mut [u8]| {
        let mut scratch = Vec::new();
        for (j, dst) in block.chunks_exact_mut(stride).enumerate() {
            let y = offset / stride + j;
            let prev = if y == 0 { &zero } else { &rows[y - 1] };
            match strategy {
                Strategy::Fixed(kind) => {
                    dst[0] = kind;
                    apply(kind, &rows[y], prev, bpp, palette, &mut dst[1..]);
                }
                Strategy::Adaptive => {
                    scratch.resize(width, 0);
                    let mut best = u64::MAX;
                    for kind in 0..5 {
                        apply(kind, &rows[y], prev, bpp, palette, &mut scratch);
                        let cost = cost(&scratch);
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
    if palette && matches!(strategy, Strategy::Adaptive) && rows.len() >= 32 && (8192..=crate::par::WORKING_PIXELS).contains(&(rows.len() * width)) {
        crate::par::fill(&mut out, 8 * stride, fill);
    } else {
        fill(0, &mut out);
    }
    out
}

fn scalar_cost(row: &[u8]) -> u64 {
    row.iter().map(|&b| (b as i8).unsigned_abs() as u64).sum()
}

fn cost(row: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 32 && is_x86_feature_detected!("avx2") {
        // SAFETY: checked above, including for CPUs without AVX2.
        return unsafe { avx2_cost(row) };
    }
    scalar_cost(row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_cost(row: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut sum = zero;
    let (blocks, tail) = row.as_chunks::<32>();
    for block in blocks {
        // SAFETY: a complete block holds 32 bytes. SAD treats abs(-128) as unsigned 128.
        let bytes = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(_mm256_abs_epi8(bytes), zero));
    }
    let mut lanes = [0u64; 4];
    // SAFETY: four u64 lanes hold the full vector.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    lanes.iter().sum::<u64>() + scalar_cost(tail)
}

// Process 16 residuals at once. Strict comparisons preserve Paeth's
// left, above, upper-left tie priority. Return the first scalar tail index.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn paeth_blocks(row: &[u8], prev: &[u8], out: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    assert_eq!(row.len(), prev.len());
    assert_eq!(row.len(), out.len());
    let mut i = 1;
    while i + 16 <= row.len() {
        // SAFETY: each load (including the left neighbours) and store
        // stays inside its row. Widen before computing signed differences.
        unsafe {
            let widen = |s: &[u8]| _mm256_cvtepu8_epi16(_mm_loadu_si128(s.as_ptr().cast()));
            let a = widen(&row[i - 1..]);
            let b = widen(&prev[i..]);
            let c = widen(&prev[i - 1..]);
            let da = _mm256_sub_epi16(b, c);
            let db = _mm256_sub_epi16(a, c);
            let pa = _mm256_abs_epi16(da);
            let pb = _mm256_abs_epi16(db);
            let pc = _mm256_abs_epi16(_mm256_add_epi16(da, db));
            let ab = _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi16(pa, pb));
            let pred = _mm256_blendv_epi8(ab, c, _mm256_cmpgt_epi16(_mm256_min_epi16(pa, pb), pc));
            let bytes = _mm_packus_epi16(_mm256_castsi256_si128(pred), _mm256_extracti128_si256::<1>(pred));
            let pixels = _mm_loadu_si128(row[i..].as_ptr().cast());
            _mm_storeu_si128(out[i..].as_mut_ptr().cast(), _mm_sub_epi8(pixels, bytes));
        }
        i += 16;
    }
    i
}

fn apply(kind: u8, row: &[u8], prev: &[u8], bpp: usize, palette: bool, out: &mut [u8]) {
    match kind {
        0 => return out.copy_from_slice(row),
        1 => {
            let prefix = bpp.min(row.len());
            out[..prefix].copy_from_slice(&row[..prefix]);
            for ((dst, a), b) in out[prefix..].iter_mut().zip(&row[prefix..]).zip(row) {
                *dst = a.wrapping_sub(*b);
            }
            return;
        }
        2 => {
            for ((dst, a), b) in out.iter_mut().zip(row).zip(prev) {
                *dst = a.wrapping_sub(*b);
            }
            return;
        }
        _ => {}
    }
    if palette && bpp == 1 && !row.is_empty() {
        out[0] = row[0].wrapping_sub(if kind == 3 { prev[0] / 2 } else { prev[0] });
        if kind == 3 {
            for i in 1..row.len() {
                out[i] = row[i].wrapping_sub(((row[i - 1] as u16 + prev[i] as u16) / 2) as u8);
            }
        } else {
            let start = 1;
            #[cfg(target_arch = "x86_64")]
            let start = if row.len() >= 17 && is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is supported. The first pixel is already written.
                unsafe { paeth_blocks(row, prev, out) }
            } else {
                start
            };
            for i in start..row.len() {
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
        out[i] = row[i].wrapping_sub(predicted);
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
    fn signed_cost_includes_minimum_and_partial_vectors() {
        let bytes: Vec<u8> = (0..511).map(|i| i as u8).collect();
        for n in 0..=bytes.len() {
            assert_eq!(cost(&bytes[..n]), scalar_cost(&bytes[..n]));
        }
    }

    #[test]
    fn palette_filters_match_generic_filters_at_block_edges() {
        // Include the first pixel, first row, partial block and Paeth ties.
        for (w, h) in [(1, 1), (16, 2), (17, 3), (18, 5), (32, 2), (33, 3), (259, 65)] {
            let rows: Vec<Vec<u8>> = (0..h).map(|y| (0..w).map(|x| ((x * x + 31 * y + x * y) % 256) as u8).collect()).collect();
            for strategy in [Strategy::Fixed(3), Strategy::Fixed(4), Strategy::Adaptive] {
                assert_eq!(filter_rows(&rows, 1, strategy, true), filter_rows(&rows, 1, strategy, false));
            }
            assert_eq!(palette_idat(&rows), best_idat(&rows, 1));
        }
    }
}
