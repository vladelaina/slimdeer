// Included by filter_enc.c. The reference is constant across filter levels
// of one macroblock. Keep the individual scores to preserve the original
// order of double additions even when just one chroma plane changes.
#ifndef SLIMDEER_FILTER_SSIM_H_
#define SLIMDEER_FILTER_SSIM_H_

#if VP8_SSIM_KERNEL != 3
#error The filter statistics require the 7-tap SSIM kernel.
#endif

#ifdef SLIMDEER_FILTER_AVX2
#include "filter_ssim_avx2.h"
extern int slimdeer_webp_has_avx2(void);
#endif

typedef void (*ScorePlaneFunc)(const uint8_t*, const uint8_t*, int, int, double*);

typedef struct {
  uint8_t previous[YUV_SIZE_ENC];
  double y[100], u[36], v[36], sum;
  int valid;
  ScorePlaneFunc score;
} FilterSSIM;

static int SamePlane(const uint8_t* a, const uint8_t* b, int size) {
  int row;
  for (row = 0; row < size; ++row) {
    if (memcmp(a + row * BPS, b + row * BPS, size) != 0) return 0;
  }
  return 1;
}

// dsp/ssim.c uses the outer product of [1,2,3,4,3,2,1]. Accumulate
// horizontal moments, then vertical moments. Even the second moments
// fit in uint32_t (at most 256 * 255 * 255). Only chroma needs clipping.
static WEBP_INLINE void ScorePlane(const uint8_t* a, const uint8_t* b,
                                   int size, int inset, double* scores) {
  VP8DistoStats rows[16][10];
  const int width = size - 2 * inset;
  const int luma = (inset == VP8_SSIM_KERNEL);
  int x, y, k;
  for (y = 0; y < size; ++y) {
    for (x = inset; x < size - inset; ++x) {
      const int left = luma || x >= 3 ? x - 3 : 0;
      const int right = luma || x + 4 <= size ? x + 4 : size;
      VP8DistoStats h = {0};
      for (k = left; k < right; ++k) {
        const uint32_t w = 4 - (x > k ? x - k : k - x);
        const uint32_t p = a[y * BPS + k], q = b[y * BPS + k];
        h.w += w;
        h.xm += w * p;
        h.ym += w * q;
        h.xxm += w * p * p;
        h.xym += w * p * q;
        h.yym += w * q * q;
      }
      rows[y][x - inset] = h;
    }
  }
  for (y = inset; y < size - inset; ++y) {
    const int top = luma || y >= 3 ? y - 3 : 0;
    const int bottom = luma || y + 4 <= size ? y + 4 : size;
    for (x = 0; x < width; ++x) {
      VP8DistoStats s = {0};
      for (k = top; k < bottom; ++k) {
        const uint32_t w = 4 - (y > k ? y - k : k - y);
        const VP8DistoStats* const h = &rows[k][x];
        s.w += w * h->w;
        s.xm += w * h->xm;
        s.ym += w * h->ym;
        s.xxm += w * h->xxm;
        s.xym += w * h->xym;
        s.yym += w * h->yym;
      }
      *scores++ = luma ? VP8SSIMFromStats(&s) : VP8SSIMFromStatsClipped(&s);
    }
  }
}

static double GetMBSSIM(FilterSSIM* cache, const uint8_t* a, const uint8_t* b) {
  const uint8_t* const old = cache->previous;
  const int same_y = cache->valid && SamePlane(old + Y_OFF_ENC, b + Y_OFF_ENC, 16);
  const int same_u = cache->valid && SamePlane(old + U_OFF_ENC, b + U_OFF_ENC, 8);
  const int same_v = cache->valid && SamePlane(old + V_OFF_ENC, b + V_OFF_ENC, 8);
  double sum = 0.;
  int x, y;
  if (same_y && same_u && same_v) return cache->sum;
  if (!cache->valid) {
    cache->score = ScorePlane;
#ifdef SLIMDEER_FILTER_AVX2
    if (slimdeer_webp_has_avx2()) cache->score = ScorePlaneAVX2;
#endif
  }
  if (!same_y) cache->score(a + Y_OFF_ENC, b + Y_OFF_ENC, 16, 3, cache->y);
  if (!same_u) cache->score(a + U_OFF_ENC, b + U_OFF_ENC, 8, 1, cache->u);
  if (!same_v) cache->score(a + V_OFF_ENC, b + V_OFF_ENC, 8, 1, cache->v);
  for (x = 0; x < 100; ++x) sum += cache->y[x];
  for (x = 0; x < 6; ++x) {
    for (y = 0; y < 6; ++y) {
      sum += cache->u[y * 6 + x];
      sum += cache->v[y * 6 + x];
    }
  }
  memcpy(cache->previous, b, YUV_SIZE_ENC);
  cache->valid = 1;
  cache->sum = sum;
  return sum;
}

#endif  // SLIMDEER_FILTER_SSIM_H_
