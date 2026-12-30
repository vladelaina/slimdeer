//! Squared radii within which a nearest-color hint is guaranteed to win.
use super::{Color, DIM};

pub(super) fn compute<const OPAQUE: bool>(colors: &[Color]) -> Vec<f32> {
    let mut gaps = vec![f64::MAX; colors.len()];
    fill::<OPAQUE>(colors, &mut gaps);
    // Half the gap, squared in distance's units, with a margin for rounding.
    gaps.into_iter().map(|g| if g == f64::MAX { 0.0 } else { (g / 8.0 * (1.0 - 1e-3)) as f32 }).collect()
}

fn fill<const OPAQUE: bool>(colors: &[Color], gaps: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if OPAQUE && (5..=256).contains(&colors.len()) && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected on this CPU.
        return unsafe { opaque_avx2(colors, gaps) };
    }
    scalar::<OPAQUE>(colors, gaps);
}

fn scalar<const OPAQUE: bool>(colors: &[Color], gaps: &mut [f64]) {
    // Each unordered pair contributes to both nearest-neighbour radii.
    // Opaque colors repeat three squares. Keep all six additions in order.
    for p in 0..colors.len() {
        let mut nearest = gaps[p];
        for q in p + 1..colors.len() {
            let square = |k: usize| (colors[p][k] as f64 - colors[q][k] as f64).powi(2);
            let d = if OPAQUE {
                let [x, y, z] = [0, 1, 2].map(square);
                x + y + z + x + y + z
            } else {
                (0..DIM).map(square).sum()
            };
            nearest = nearest.min(d);
            gaps[q] = gaps[q].min(d);
        }
        gaps[p] = nearest;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn opaque_avx2(colors: &[Color], gaps: &mut [f64]) {
    use std::arch::x86_64::*;
    let mut channels = [[0.; 256]; 3];
    for (i, color) in colors.iter().enumerate() {
        for k in 0..3 {
            channels[k][i] = f64::from(color[k]);
        }
    }
    for i in 0..colors.len() {
        let mut min = _mm256_set1_pd(gaps[i]);
        let mut j = i + 1;
        while j + 4 <= colors.len() {
            let square = |k: usize| {
                let row = &channels[k];
                // SAFETY: the slice contains four doubles. loadu needs no alignment.
                let v = unsafe { _mm256_loadu_pd(row[j..j + 4].as_ptr()) };
                let delta = _mm256_sub_pd(_mm256_set1_pd(row[i]), v);
                _mm256_mul_pd(delta, delta)
            };
            let (x, y, z) = (square(0), square(1), square(2));
            let xyz = _mm256_add_pd(_mm256_add_pd(x, y), z);
            let d = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(xyz, x), y), z);
            min = _mm256_min_pd(min, d);
            let p = gaps[j..j + 4].as_mut_ptr();
            // SAFETY: four initialized, exclusively borrowed doubles.
            unsafe { _mm256_storeu_pd(p, _mm256_min_pd(_mm256_loadu_pd(p), d)) };
            j += 4;
        }
        let mut lanes = [0.; 4];
        // SAFETY: lanes has room for all four results.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), min) };
        let mut nearest = lanes.into_iter().fold(f64::MAX, f64::min);
        while j < colors.len() {
            let [x, y, z] = [0, 1, 2].map(|k| (channels[k][i] - channels[k][j]).powi(2));
            let d = x + y + z + x + y + z;
            gaps[j] = gaps[j].min(d);
            nearest = nearest.min(d);
            j += 1;
        }
        gaps[i] = nearest;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{color::to_color, RGBA};

    #[test]
    fn opaque_gaps_match_all_six_components() {
        for n in [1, 2, 3, 4, 5, 15, 16, 255, 256] {
            let mut colors: Vec<_> = (0..n).map(|i| to_color(RGBA::new(i as u8, (i * 73) as u8, (i * 11) as u8, 255))).collect();
            if n > 5 {
                colors[n - 1] = colors[0];
            }
            let mut expected = vec![f64::MAX; n];
            let mut actual = expected.clone();
            scalar::<false>(&colors, &mut expected);
            fill::<true>(&colors, &mut actual);
            assert!(actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
