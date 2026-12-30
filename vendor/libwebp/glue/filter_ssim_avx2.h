// Eight adjacent SSIM windows per vector. Only the integer moments
// change implementation. The scalar score and summation order stay intact.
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

static FILTER_AVX2 inline __m256i LoadPixels(const uint8_t* p) {
  return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
}

static FILTER_AVX2 void ScoreWindows(const uint8_t* a, const uint8_t* b,
                                     int size, int offset, int first, int count,
                                     double* scores) {
  const int chroma = size == 8;
  const int pad = chroma ? 2 : 0;
  const int width = chroma ? 6 : 10;
  // Clipping the 7-tap kernel at the edges of an 8x8 chroma plane.
  static const uint32_t weights[6] = {13, 15, 16, 16, 15, 13};
  __m256i rows[5][16];
  int i, k, y;
  for (i = 0; i < 5; ++i) {
    for (k = 0; k < pad; ++k) {
      rows[i][k] = rows[i][pad + size + k] = _mm256_setzero_si256();
    }
  }
  for (y = 0; y < size; ++y) {
    const uint8_t* u = a + y * BPS + offset;
    const uint8_t* v = b + y * BPS + offset;
    uint8_t au[16] = {0}, bv[16] = {0};
    __m256i taps[5][7];
    if (chroma) {
      memcpy(au + pad, u, 8);
      memcpy(bv + pad, v, 8);
      u = au;
      v = bv;
    }
    for (k = 0; k < 7; ++k) {
      const __m256i x = LoadPixels(u + k);
      const __m256i z = LoadPixels(v + k);
      taps[0][k] = x;
      taps[1][k] = z;
      taps[2][k] = _mm256_mullo_epi32(x, x);
      taps[3][k] = _mm256_mullo_epi32(x, z);
      taps[4][k] = _mm256_mullo_epi32(z, z);
    }
    for (i = 0; i < 5; ++i) rows[i][y + pad] = Weighted7(taps[i]);
  }
  for (y = 0; y < width; ++y) {
    uint32_t m[5][8];
    for (i = 0; i < 5; ++i) {
      _mm256_storeu_si256((__m256i*)m[i], Weighted7(rows[i] + y));
    }
    for (k = 0; k < count; ++k) {
      const int lane = first + k;
      const VP8DistoStats s = {chroma ? weights[k] * weights[y] : 256,
          m[0][lane], m[1][lane], m[2][lane], m[3][lane], m[4][lane]};
      scores[y * width + k] = chroma ? VP8SSIMFromStatsClipped(&s)
                                     : VP8SSIMFromStats(&s);
    }
  }
}

static FILTER_AVX2 void ScorePlaneAVX2(const uint8_t* a, const uint8_t* b,
                                      int size, int inset, double* scores) {
  (void)inset;
  if (size == 8) {
    ScoreWindows(a, b, 8, 0, 0, 6, scores);
  } else {
    // The last two luma windows use lanes 6 and 7 of a shifted vector.
    // Its last load ends at column 15, inside the source row.
    ScoreWindows(a, b, 16, 0, 0, 8, scores);
    ScoreWindows(a, b, 16, 2, 6, 2, scores + 8);
  }
}

#undef FILTER_AVX2
#endif  // SLIMDEER_FILTER_SSIM_AVX2_H_
