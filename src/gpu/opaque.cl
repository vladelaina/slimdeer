// Opaque stills only. Rank the set bits in RGB order, the same order as
// the host radix sort. A 2 MiB bit set covers all 24-bit RGB values.
#ifdef OPAQUE_MAPS
uint rgb_key(uchar4 p) {
    return ((uint)p.x << 16) | ((uint)p.y << 8) | p.z;
}

kernel void mark_rgb(global const uchar4 *pixels, global uint *bits, uint n) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint key = rgb_key(pixels[i]);
    atomic_or(&bits[key >> 5], 1u << (key & 31));
}

// Exclusive prefix per word, plus one count per block for a small host scan.
kernel void rank_words(global const uint *bits, global uint *rank, global uint *blocks) {
    local uint scan[BLOCK];
    uint i = get_global_id(0), lane = get_local_id(0);
    uint count = popcount(bits[i]);
    scan[lane] = count;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 1; step < BLOCK; step *= 2) {
        uint add = lane >= step ? scan[lane - step] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        scan[lane] += add;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    rank[i] = scan[lane] - count;
    if (lane == BLOCK - 1) blocks[get_group_id(0)] = scan[lane];
}

kernel void index_rgb(global const uchar4 *pixels, global const uint *bits,
                      global const uint *rank, global const uint *blocks,
                      global uint *ids, global uint *bins, uint n) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint key = rgb_key(pixels[i]), word = key >> 5;
    uint below = (1u << (key & 31)) - 1u;
    uint id = blocks[word / BLOCK] + rank[word] + popcount(bits[word] & below);
    ids[i] = id;
    if (atomic_inc(&bins[2*id+1]) == 0) bins[2*id] = key;
}

// Preserve all six additions from color::distance. Colors come from the
// host's exact Oklab transform, shared by all pixels of the same color.
float delta_squared(float3 a, float3 b) {
    float3 v = a - b;
    float3 d = v * v;
    return (d.x + d.y + d.z + d.x + d.y + d.z) * 0.5f;
}

kernel void contrast_rgb(global const float4 *colors, global const uint *ids,
                         global float *contrast, int w, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float3 p = colors[ids[i]].xyz;
    float d = 0.f;
    if (i % w) d = max(d, delta_squared(p, colors[ids[i-1]].xyz));
    if (i % w + 1 < w) d = max(d, delta_squared(p, colors[ids[i+1]].xyz));
    if (i >= w) d = max(d, delta_squared(p, colors[ids[i-w]].xyz));
    if (i + w < n) d = max(d, delta_squared(p, colors[ids[i+w]].xyz));
    contrast[i] = sqrt(d);
}

kernel void smooth_rgb(global const float *contrast, global uchar *smooth,
                       int w, int h, int radius, float limit) {
    int i = get_global_id(0);
    if (i >= w*h) return;
    int x = i % w, y = i / w;
    float peak = 0.f;
    for (int v = max(y-radius, 0); v <= min(y+radius, h-1); ++v)
        for (int u = max(x-radius, 0); u <= min(x+radius, w-1); ++u)
            peak = max(peak, contrast[v*w+u]);
    smooth[i] = peak > 0.f && peak <= limit;
}

// Only used with unit feedback gain and exact integer totals. Each source
// color can map to different indices in gradients, so count per pixel.
kernel void feedback_rgb(global const uchar4 *pixels, global const uint *ids,
                         global const uchar *indices, constant uchar4 *palette,
                         global uint *totals, uint n) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uchar4 e = abs_diff(pixels[i], palette[indices[i]]);
    uint err = max(max(e.x,e.y),max(e.z,e.w));
    atomic_add(&totals[ids[i]], min(err+32u,255u));
}

// For a source color with distances a <= b <= c, an offset shorter
// than (b-a)/2 preserves its winner. Below (c-a)/2 only the first two
// can win. Keep a rounding margin and truncate the low bits of the
// positive squared radii before storing one palette index in each.
kernel void closest_two(global const float4 *entries, constant const float4 *palette,
                        global uint2 *out, int n, int colors) {
    int i = get_global_id(0);
    if (i >= n) return;
    float3 p = entries[i].xyz;
    float a = FLT_MAX, b = FLT_MAX, c = FLT_MAX;
    int first = 0, second = 0;
    for (int j = 0; j < colors; ++j) {
        float d = delta_squared(p, palette[j].xyz);
        second = d < a ? first : d < b ? j : second;
        first = d < a ? j : first;
        c = min(c, max(d, b));
        b = min(b, max(d, a));
        a = min(a, d);
    }
    float r = max(0.f, (sqrt(b) - sqrt(a)) * 0.5f - 0.002f);
    float s = max(0.f, (sqrt(c) - sqrt(a)) * 0.5f - 0.002f);
    out[i] = (uint2)((as_uint(r*r) & 0xffffff00u) | (a == b ? 255 : first),
                     (as_uint(s*s) & 0xffffff00u) | second);
}
#endif
