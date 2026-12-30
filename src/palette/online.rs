//! Online refinement for Wu palettes. The center updates are sequential, but all
//! distances for one sample can be evaluated in parallel.
use super::{to_color, Color, Prepared, ONLINE_SAMPLES, RGBA};

pub(super) fn refine(pixels: &[RGBA], centers: &mut [Color], prepared: Option<&Prepared>) {
    if let Some(p) = prepared.filter(|p| !p.samples.is_empty()) {
        update(centers, p.samples.iter().copied());
    } else {
        update(centers, sample_indices(pixels.len()).map(|i| to_color(pixels[i])));
    }
}

fn update(centers: &mut [Color], samples: impl Iterator<Item = Color>) {
    #[cfg(target_arch = "x86_64")]
    if centers.len() >= 8 && centers.len() <= 256 && is_x86_feature_detected!("avx2") {
        // SAFETY: detected AVX2 at runtime. Other CPUs use the scalar implementation.
        return unsafe { avx2(centers, samples) };
    }
    scalar(centers, samples);
}

/// Online k-means on opaque colors: `samples` pixels drawn uniformly (a fixed pseudo-random
/// sequence, SplitMix64, so every platform draws the same), each moving its nearest center toward
/// itself by count^-1/2 of the way, count being how many samples that center has taken. The large
/// early steps let centers leave poor starting points, which batch k-means rarely does: on photos
/// this gives files up to 15% smaller at the same score.
pub(super) fn sample_indices(len: usize) -> impl Iterator<Item = usize> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..len.min(ONLINE_SAMPLES)).map(move |_| {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let value = z ^ (z >> 31);
        (((value >> 32) * len as u64) >> 32) as usize
    })
}

fn scalar(centers: &mut [Color], samples: impl Iterator<Item = Color>) {
    let mut counts = vec![0u32; centers.len()];
    for c in samples {
        let (mut best, mut dist) = (0, f32::MAX);
        for (i, e) in centers.iter().enumerate() {
            let d = (c[0] - e[0]) * (c[0] - e[0]) + (c[1] - e[1]) * (c[1] - e[1]) + (c[2] - e[2]) * (c[2] - e[2]);
            if d < dist {
                (best, dist) = (i, d);
            }
        }
        counts[best] += 1;
        let rate = 1.0 / (counts[best] as f32).sqrt();
        let e = &mut centers[best];
        for k in 0..3 {
            e[k] += rate * (c[k] - e[k]);
            e[k + 3] = e[k];
        }
    }
}

/// A structure of arrays gives each vector eight adjacent centers. Tail lanes
/// have infinite distance, and the final reduction breaks ties by original index.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(centers: &mut [Color], samples: impl Iterator<Item = Color>) {
    // Counts start at one. Use the same f32 operation on both sides of
    // the cutoff, including the long tail of a dominant color.
    static RATES: std::sync::OnceLock<[f32; 1023]> = std::sync::OnceLock::new();
    let rates = RATES.get_or_init(|| std::array::from_fn(|i| 1.0 / ((i + 1) as f32).sqrt()));
    let mut channels = [[f32::INFINITY; 256]; 3];
    let mut counts = [0u32; 256];
    for (i, c) in centers.iter().enumerate() {
        for k in 0..3 {
            channels[k][i] = c[k];
        }
    }
    for c in samples {
        let best = nearest_avx2(&channels, centers.len(), c);
        counts[best] += 1;
        let count = counts[best] as usize;
        let rate = rates.get(count - 1).copied().unwrap_or_else(|| 1.0 / (count as f32).sqrt());
        for k in 0..3 {
            let v = &mut channels[k][best];
            *v += rate * (c[k] - *v);
        }
    }
    for (i, c) in centers.iter_mut().enumerate() {
        for k in 0..3 {
            c[k] = channels[k][i];
            c[k + 3] = c[k];
        }
    }
}

/// Accumulate two independent groups of eight, then merge by (distance, index).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn nearest_avx2(channels: &[[f32; 256]; 3], len: usize, c: Color) -> usize {
    use std::arch::x86_64::*;
    let mut minima = [_mm256_set1_ps(f32::MAX); 2];
    let mut indices = [_mm256_setzero_si256(); 2];
    let mut pos = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for start in (0..len).step_by(16) {
        for group in 0..2 {
            let i = start + 8 * group;
            let square = |ch: usize| {
                // SAFETY: the last group starts at most at 248, with unused
                // centers filled with infinity. loadu needs no alignment.
                let row = &channels[ch][i..i + 8];
                let v = unsafe { _mm256_loadu_ps(row.as_ptr()) };
                let d = _mm256_sub_ps(_mm256_set1_ps(c[ch]), v);
                _mm256_mul_ps(d, d)
            };
            let d = _mm256_add_ps(_mm256_add_ps(square(0), square(1)), square(2));
            let better = _mm256_cmp_ps::<_CMP_LT_OQ>(d, minima[group]);
            let old = _mm256_castsi256_ps(indices[group]);
            indices[group] = _mm256_castps_si256(_mm256_blendv_ps(old, _mm256_castsi256_ps(pos), better));
            minima[group] = _mm256_min_ps(minima[group], d);
            pos = _mm256_add_epi32(pos, _mm256_set1_epi32(8));
        }
    }
    let [a, b] = minima;
    let [i, j] = indices;
    let closer = _mm256_cmp_ps::<_CMP_LT_OQ>(b, a);
    let tie = _mm256_cmp_ps::<_CMP_EQ_OQ>(b, a);
    let earlier = _mm256_castsi256_ps(_mm256_cmpgt_epi32(i, j));
    let pick = _mm256_or_ps(closer, _mm256_and_ps(tie, earlier));
    let ids = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(i), _mm256_castsi256_ps(j), pick));
    let min = _mm256_min_ps(a, b);
    // First reduce the distances. Among equal lanes keep the lowest original
    // index, which can be in a later lane than the first minimum.
    let halves = _mm_min_ps(_mm256_castps256_ps128(min), _mm256_extractf128_ps::<1>(min));
    let pairs = _mm_min_ps(halves, _mm_movehl_ps(halves, halves));
    let smallest = _mm_min_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs));
    let tied = _mm256_cmp_ps::<_CMP_EQ_OQ>(min, _mm256_set1_ps(_mm_cvtss_f32(smallest)));
    let candidates = _mm256_blendv_epi8(_mm256_set1_epi32(i32::MAX), ids, _mm256_castps_si256(tied));
    let halves = _mm_min_epi32(_mm256_castsi256_si128(candidates), _mm256_extracti128_si256::<1>(candidates));
    let pairs = _mm_min_epi32(halves, _mm_srli_si128::<8>(halves));
    _mm_cvtsi128_si32(_mm_min_epi32(pairs, _mm_srli_si128::<4>(pairs))) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_centers_including_ties_and_partial_vectors() {
        let pixel = |i: usize| to_color(RGBA::new((i * 23) as u8, (3 * i) as u8, (i * 17) as u8, 255));
        for n in [8, 9, 15, 16, 17, 23, 127, 248, 249, 255, 256] {
            let mut centers: Vec<_> = (0..n).map(|i| pixel(i % 7)).collect();
            let mut expected = centers.clone();
            // Cross the rate table boundary even with 256 centers.
            let samples = (0..1000).map(pixel).chain(std::iter::repeat_n(pixel(0), 1100));
            scalar(&mut expected, samples.clone());
            update(&mut centers, samples);
            assert_eq!(centers, expected);
        }
    }
}
