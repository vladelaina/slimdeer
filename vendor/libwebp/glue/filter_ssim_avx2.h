// Exact filter-search scores. Keep the scalar order of addition in GetMBSSIM.
#ifndef SLIMDEER_FILTER_SSIM_AVX2_H_
#define SLIMDEER_FILTER_SSIM_AVX2_H_

#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define FILTER_AVX2 __attribute__((target("avx2")))
#else
// MSVC emits the intrinsics inside these functions without /arch:AVX2.
#define FILTER_AVX2
#endif

// [1, 2, 3, 4, 3, 2, 1] on both axes. The largest second moment
// is 16 * 16 * 255^2, well within a 32-bit lane.
static FILTER_AVX2 inline __m256i Weighted7(const __m256i* p) {
  const __m256i outer = _mm256_add_epi32(p[0], p[6]);
  const __m256i middle = _mm256_add_epi32(p[1], p[5]);
  const __m256i inner = _mm256_add_epi32(p[2], p[4]);
  const __m256i center = _mm256_add_epi32(p[3], p[3]);
  const __m256i twice = _mm256_add_epi32(middle, _mm256_add_epi32(inner, center));
  return _mm256_add_epi32(_mm256_add_epi32(outer, inner),
                          _mm256_slli_epi32(twice, 1));
}

// Four copies of dsp/ssim.c's SSIMCalculation. The variance of a bounded
// sample is at most 255^2 / 4. After scaling by n^2 (n <= 256), the sum of
// two variances plus 60*n^2 fits in int32_t. Intermediate products cancel
// modulo 2^32, including the signed covariance before its clamp at zero.
static FILTER_AVX2 inline void ScoreFour(uint32_t m[5][8], int x,
                                         __m128i n, double* scores) {
  const __m128i a = _mm_loadu_si128((const __m128i*)(m[0] + x));
  const __m128i b = _mm_loadu_si128((const __m128i*)(m[1] + x));
  const __m128i aa = _mm_loadu_si128((const __m128i*)(m[2] + x));
  const __m128i ab = _mm_loadu_si128((const __m128i*)(m[3] + x));
  const __m128i bb = _mm_loadu_si128((const __m128i*)(m[4] + x));
  const __m128i variance = _mm_sub_epi32(
      _mm_mullo_epi32(_mm_add_epi32(aa, bb), n),
      _mm_add_epi32(_mm_mullo_epi32(a, a), _mm_mullo_epi32(b, b)));
  const __m128i cov = _mm_max_epi32(_mm_setzero_si128(),
      _mm_sub_epi32(_mm_mullo_epi32(ab, n), _mm_mullo_epi32(a, b)));
  const __m128i n2 = _mm_mullo_epi32(n, n);
  const __m128i c2 = _mm_mullo_epi32(n2, _mm_set1_epi32(60));
  const __m256d num = _mm256_cvtepi32_pd(
      _mm_srli_epi32(_mm_add_epi32(c2, _mm_add_epi32(cov, cov)), 8));
  const __m256d den = _mm256_cvtepi32_pd(
      _mm_srli_epi32(_mm_add_epi32(c2, variance), 8));

  // Both factors are exact integers in double. The last multiply rounds
  // once, exactly like converting the scalar uint64_t product to double.
  const __m256d u = _mm256_cvtepi32_pd(a);
  const __m256d v = _mm256_cvtepi32_pd(b);
  const __m256d c1 = _mm256_cvtepi32_pd(_mm_mullo_epi32(n2, _mm_set1_epi32(20)));
  const __m256d c3 = _mm256_cvtepi32_pd(_mm_slli_epi32(n2, 6));
  const __m256d uv = _mm256_mul_pd(u, v);
  const __m256d ss = _mm256_add_pd(_mm256_mul_pd(u, u), _mm256_mul_pd(v, v));
  const __m256d ratio = _mm256_div_pd(
      _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(uv, uv), c1), num),
      _mm256_mul_pd(_mm256_add_pd(ss, c1), den));
  _mm256_storeu_pd(scores, _mm256_blendv_pd(
      ratio, _mm256_set1_pd(1.), _mm256_cmp_pd(ss, c3, _CMP_LT_OQ)));
}

static FILTER_AVX2 inline __m256i Horizontal(const uint32_t* row) {
  __m256i taps[7];
  int k;
  for (k = 0; k < 7; ++k) {
    taps[k] = _mm256_loadu_si256((const __m256i*)(row + k));
  }
  return Weighted7(taps);
}

static FILTER_AVX2 void ScorePlaneAVX2(const uint8_t* a, const uint8_t* b,
                                       int size, int inset, double* scores) {
  static const int weights[6] = {13, 15, 16, 16, 15, 13};
  const int chroma = size == 8;
  const int pad = VP8_SSIM_KERNEL - inset;
  const int width = size - 2 * inset;
  __m256i rows[5][2][16];
  int y, k;
  if (chroma) {
    for (k = 0; k < 5; ++k) {
      rows[k][0][0] = rows[k][0][1] = rows[k][0][10] = rows[k][0][11] =
          _mm256_setzero_si256();
    }
  }

  // Compute products once per pixel. Even 255 * 255 fits in uint16_t.
  for (y = 0; y < size; ++y) {
    const __m128i* p = (const __m128i*)(a + y * BPS);
    const __m128i* q = (const __m128i*)(b + y * BPS);
    const __m256i u = _mm256_cvtepu8_epi16(
        chroma ? _mm_loadl_epi64(p) : _mm_loadu_si128(p));
    const __m256i v = _mm256_cvtepu8_epi16(
        chroma ? _mm_loadl_epi64(q) : _mm_loadu_si128(q));
    const __m256i products[5] = {u, v, _mm256_mullo_epi16(u, u),
        _mm256_mullo_epi16(u, v), _mm256_mullo_epi16(v, v)};
    for (k = 0; k < 5; ++k) {
      rows[k][0][y + pad] = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(products[k]));
      if (!chroma) {
        rows[k][1][y] = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(products[k], 1));
      }
    }
  }

  for (y = 0; y < width; ++y, scores += width) {
    uint32_t moments[5][8], tail[5][8];
    for (k = 0; k < 5; ++k) {
      uint32_t row[16];
      if (chroma) {
        memset(row, 0, sizeof(row));
      } else {
        _mm256_storeu_si256((__m256i*)(row + 8), Weighted7(rows[k][1] + y));
      }
      _mm256_storeu_si256((__m256i*)(row + pad), Weighted7(rows[k][0] + y));
      _mm256_storeu_si256((__m256i*)moments[k], Horizontal(row));
      if (!chroma) _mm256_storeu_si256((__m256i*)tail[k], Horizontal(row + 2));
    }
    // Overlap the last two windows instead of reading beyond a 6- or
    // 10-element output row. Clipped chroma uses the actual kernel weights.
    if (chroma) {
      const __m128i wy = _mm_set1_epi32(weights[y]);
      ScoreFour(moments, 0, _mm_mullo_epi32(wy, _mm_setr_epi32(13, 15, 16, 16)), scores);
      ScoreFour(moments, 2, _mm_mullo_epi32(wy, _mm_setr_epi32(16, 16, 15, 13)), scores + 2);
    } else {
      const __m128i n = _mm_set1_epi32(256);
      ScoreFour(moments, 0, n, scores);
      ScoreFour(moments, 4, n, scores + 4);
      ScoreFour(tail, 4, n, scores + 6);
    }
  }
}

#undef FILTER_AVX2
#endif  // SLIMDEER_FILTER_SSIM_AVX2_H_
