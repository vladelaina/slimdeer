// SSIMULACRA2 as in vendor/fast-ssim2/src/pipeline. Keep the order of
// operations, in particular the two different Gaussian recurrences.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// Opaque k-means assignment. Keep both backgrounds' three additions,
// matching color::Nearest. A tied minimum goes back to the CPU so it can
// apply the previous iteration's hint and its exact search order. Index
// 255 doubles as this marker, so a 256th winner is also checked on CPU.
kernel void assign_colors(global const float4 *entries, constant const float4 *centers,
                          global uchar *picks, int count, int colors) {
    int i = get_global_id(0);
    if (i >= count) return;
    float3 p = entries[i].xyz;
    float best = FLT_MAX;
    int index = 0;
    for (int j = 0; j < colors; ++j) {
        float3 delta = p - centers[j].xyz;
        float3 d = delta * delta;
        float distance = (d.x + d.y + d.z + d.x + d.y + d.z) * 0.5f;
        index = distance < best ? j : (distance == best ? 255 : index);
        best = min(best, distance);
    }
    picks[i] = index;
}

float3 positive_xyb(float3 rgb) {
    const float3 b = (float3)(0.078f, 0.078f, 1.f - 0.24342269f - 0.20476745f);
    const float3 g = (float3)(1.f - 0.078f - 0.30f, 1.f - 0.078f - 0.23f, 0.20476745f);
    const float3 r = (float3)(0.30f, 0.23f, 0.24342269f);
    float3 m = fma(r, (float3)rgb.x, fma(g, (float3)rgb.y, fma(b, (float3)rgb.z, (float3)0.0037930734f)));

    // CubeRootAndAdd. Opsin bias keeps every input strictly positive.
    float3 u = as_float3(0x54800000 - (as_int3(m) >> 23) * 0x002aaaaa);
    const float third = 1.f / 3.f;
    for (int i = 0; i < 3; ++i) {
        float3 u2 = u * u;
        u = fma(-third * m, u2 * u2, (4.f / 3.f) * u);
    }
    float3 u2 = u * u;
    u = fma((float3)third, fma(-m, u2 * u2, u), u);
    m = fma(u * u, m, (float3)as_float(0xbe1fb275u));
    float y = 0.5f * (m.x + m.y);
    return (float3)(0.5f * (m.x - m.y) * 14.f + 0.42f, y + 0.01f, (m.z - y) + 0.55f);
}

int mirror(int i, int n) {
    if (i < n) return i;
    if (n <= 1) return 0;
    int period = 2 * (n - 1);
    i %= period;
    return min(i, period - i);
}

// First level reads RGBA or indices with an alpha/background lookup. Further levels
// box-filter linear RGB before XYB conversion. XYB planes are column-major
// so adjacent work items in horizontal() read adjacent rows.
kernel void convert_level(global const uchar *pixels, global const uchar4 *palette, int indexed,
                          global const float *lut,
                          global const float4 *prev, global float4 *linear,
                          global float *xyb, int w, int h, int pw, int ph, int bg) {
#ifdef TILE
    // Pad the local rows to avoid bank conflicts on transposed reads.
    local float tile[3][TILE][TILE+1];
    int tx = get_local_id(0) % TILE, ty = get_local_id(0) / TILE;
    int groups = (w + TILE - 1) / TILE;
    int ox = (get_group_id(0) % groups) * TILE;
    int oy = (get_group_id(0) / groups) * TILE;
    int x = ox + tx, y = oy + ty;
    int i = y*w + x;
#else
    int i = get_global_id(0);
    int x = i % w, y = i / w;
#endif
    if (x < w && y < h) {
        float3 rgb;
        if (bg >= 0) {
            int pos = mirror(y, ph) * pw + mirror(x, pw);
            uchar4 p = indexed ? palette[pixels[pos]] : vload4(pos, pixels);
            lut += bg * 65536 + (int)p.w * 256;
            rgb = (float3)(lut[p.x], lut[p.y], lut[p.z]);
        } else {
            int a = (y * 2) * pw, b = min(y * 2 + 1, ph - 1) * pw;
            int l = x * 2, r = min(l + 1, pw - 1);
            rgb = (prev[a + l] + prev[a + r] + prev[b + l] + prev[b + r]).xyz * 0.25f;
        }
        linear[i] = (float4)(rgb, 0.f);
        float3 v = positive_xyb(rgb);
#ifdef TILE
        tile[0][ty][tx] = v.x;
        tile[1][ty][tx] = v.y;
        tile[2][ty][tx] = v.z;
#else
        int j = x * h + y;
        xyb[j] = v.x;
        xyb[j + w*h] = v.y;
        xyb[j + 2*w*h] = v.z;
#endif
    }
#ifdef TILE
    // Every lane reaches the barrier, including those outside a partial tile.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ox + ty < w && oy + tx < h) {
        int j = (ox + ty)*h + oy + tx;
        xyb[j] = tile[0][tx][ty];
        xyb[j + w*h] = tile[1][tx][ty];
        xyb[j + 2*w*h] = tile[2][tx][ty];
    }
#endif
}

// Six planes for a reference (means and second moments), nine for a
// candidate (also cross-products with the reference).
float sample_at(global const float *img, global const float *ref, int i, int op) {
    float v = img[i];
    return op == 0 ? v : v * (op == 1 ? v : ref[i]);
}

kernel void horizontal(global const float *img, global const float *ref, global float *tmp,
                       constant float4 *coeff, int w, int h, int planes, int stride,
                       int first, int channels) {
    int id = get_global_id(0);
    if (id >= planes*h) return;
    int y = id % h, plane = id / h, op = plane / channels;
    int start = (first + plane % channels) * w * h + y;
    img += start;
    ref += start;
    tmp += (plane * h + y) * stride;
    float3 last = 0.f, older = 0.f;
    // Coefficients are supplied by fast-ssim2 in groups of four lanes.
    int x = -4;
    for (; x < min(8, w); ++x) {
        float s = x >= 6 ? sample_at(img, ref, (x-6)*h, op) : 0.f;
        if (x + 4 < w) s += sample_at(img, ref, (x+4)*h, op);
        float3 v = (float3)(coeff[0].x, coeff[1].x, coeff[2].x) * s - older;
        v = fma((float3)(coeff[3].x, coeff[4].x, coeff[5].x), last, v);
        older = last;
        last = v;
        if (x >= 0) tmp[x] = v.x + (v.y + v.z);
    }
    // At x=8 the three vectors cover samples 2..13. The two taps are
    // ten pixels apart, so advancing by four needs only four new loads.
    // Select the second factor once per plane. The mean uses the identity.
    const global float *factor = op == 1 ? img : ref;
    float4 p0, p1, p2;
    if (x + 7 < w) {
        for (int j = 0; j < 4; ++j) {
            p0[j] = sample_at(img, ref, (2+j)*h, op);
            p1[j] = sample_at(img, ref, (6+j)*h, op);
            p2[j] = sample_at(img, ref, (10+j)*h, op);
        }
    }
    for (; x + 7 < w; x += 4) {
        float4 next;
        for (int j = 0; j < 4; ++j) {
            int k = min(x+j+6, w-1)*h;
            next[j] = img[k] * (op == 0 ? 1.f : factor[k]);
        }
        float4 s = p0 + (float4)(p2.zw, next.xy);
        p0 = p1;
        p1 = p2;
        p2 = next;
        float4 value[3];
        for (int c = 0; c < 3; ++c) {
            float4 k = coeff[c];
            float4 a = k * s.x;
            a = fma((float4)(0.f, k.xyz), (float4)s.y, a);
            a = fma((float4)(0.f, 0.f, k.xy), (float4)s.z, a);
            a.w = fma(k.x, s.w, a.w);
            a = fma(coeff[c+6], (float4)older[c], a);
            a = fma(coeff[c+3], (float4)last[c], a);
            older[c] = a.z;
            last[c] = a.w;
            value[c] = a;
        }
        float4 out = value[0] + (value[1] + value[2]);
        if (stride % 4 == 0)
            ((global float4 *)tmp)[x/4] = out;
        else
            vstore4(out, 0, tmp + x);
    }
    for (; x < w; ++x) {
        float s = x >= 6 ? sample_at(img, ref, (x-6)*h, op) : 0.f;
        if (x + 4 < w) s += sample_at(img, ref, (x+4)*h, op);
        float3 v = (float3)(coeff[0].x, coeff[1].x, coeff[2].x) * s - older;
        v = fma((float3)(coeff[3].x, coeff[4].x, coeff[5].x), last, v);
        older = last;
        last = v;
        if (x >= 0) tmp[x] = v.x + (v.y + v.z);
    }
}

kernel void vertical(global const float *tmp, global float * restrict blur, constant float4 *coeff, int w, int h, int planes, int stride,
                     int reference_channel) {
    int id = get_global_id(0);
    if (id >= planes*w) return;
    int plane = reference_channel < 0 ? id / w : (id / w) * 3 + reference_channel;
    int start = plane * w * h + id % w;
    tmp += (id / w) * stride * h + id % w;
    blur += start;
    float3 k = (float3)(coeff[0].x, coeff[1].x, coeff[2].x);
    float3 d = (float3)(coeff[3].x, coeff[4].x, coeff[5].x);
    float3 last = 0.f, older = 0.f;
    int y = -4;
    for (; y < min(6, h); ++y) {
        float s = y >= 6 ? tmp[(y-6)*stride] : 0.f;
        if (y + 4 < h) s += tmp[(y+4)*stride];
        float3 v = fma(k, (float3)s, fma(d, last, -older));
        older = last;
        last = v;
        if (y >= 0) blur[y*w] = v.x + (v.y + v.z);
    }
    // Issue independent loads ahead of the dependent recurrence. Keep the
    // same order of fmas and handle short columns with the scalar tail.
    for (; y + 19 < h; y += 16) {
        float samples[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            samples[j] = tmp[(y+j-6)*stride] + tmp[(y+j+4)*stride];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float3 v = fma(k, (float3)samples[j], fma(d, last, -older));
            older = last;
            last = v;
            blur[(y+j)*w] = v.x + (v.y + v.z);
        }
    }
    for (; y + 4 < h; ++y) {
        float s = tmp[(y-6)*stride] + tmp[(y+4)*stride];
        float3 v = fma(k, (float3)s, fma(d, last, -older));
        older = last;
        last = v;
        blur[y*w] = v.x + (v.y + v.z);
    }
    for (; y < h; ++y) {
        float s = y >= 6 ? tmp[(y-6)*stride] : 0.f;
        if (y + 4 < h) s += tmp[(y+4)*stride];
        float3 v = fma(k, (float3)s, fma(d, last, -older));
        older = last;
        last = v;
        if (y >= 0) blur[y*w] = v.x + (v.y + v.z);
    }
}

// Each group contributes L1 and fourth-power sums for one channel. The
// final normalization and weight walk use fast-ssim2's f64 score on host.
kernel void maps(global const float *ref, global const float *a, global const float *img,
                 global const float *b, global double *sums, int w, int h, int offset,
                 int first, int channels) {
    int n = w * h, groups = get_num_groups(0) / channels;
    int group = get_group_id(0), channel = first + group / groups, lane = get_local_id(0);
    double3 l1 = 0.0, l4 = 0.0;
    for (int i = (group % groups) * BLOCK + lane; i < n; i += groups * BLOCK) {
        int j = i + channel * n;
        int k = i + (channel - first) * n;
        float u = a[j], v = b[k], dm = u - v;
        float num = 2.f * (b[k + 2*channels*n] - u*v) + 0.0009f;
        float den = (a[j + 3*n] - u*u) + (b[k + channels*n] - v*v) + 0.0009f;
        float q = fma(-dm, dm, 1.f) * num / den;
        int t = (i % w) * h + i / w + channel * n;
        double edge = (1.0 + (double)fabs(img[t] - v)) / (1.0 + (double)fabs(ref[t] - u)) - 1.0;
        double3 errors = fmax((double3)(1.0 - (double)q, edge, -edge), (double3)0.0);
        l1 += errors;
        double3 square = errors * errors;
        l4 += square * square;
    }
    local double3 partial1[BLOCK], partial4[BLOCK];
    partial1[lane] = l1;
    partial4[lane] = l4;
    for (int step = BLOCK / 2; step > 0; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) {
            partial1[lane] += partial1[lane + step];
            partial4[lane] += partial4[lane + step];
        }
    }
    if (lane == 0) {
        vstore3(partial1[0], 2*(offset + group), sums);
        vstore3(partial4[0], 2*(offset + group)+1, sums);
    }
}
