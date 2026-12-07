// Host-side frame synthesis (DM_FRAMEGEN, nvn_fg.inc):
//   fgw_luma0 / fgw_down2   5-level quarter-resolution luma pyramid per snapshot slot
//   fgw_search / fgw_median coarse-to-fine block matching (vectors from cur to prev in level pixels) + 3x3 median
//   fgw_conf / fgw_pin      mean camera motion accumulation + still-overlay (HUD) pinning to zero motion
//   fgw_pick                per 2x2 pixels of the picture: pick best motion among {0, global mean, 3x3 block neighbours}
//   fgw_interp              per pixel: pick best of 4 nearest 2x2 tiles (5-tap plus), Catmull-Rom bidirectional warp,
//                           and newer-frame fine-detail preservation (so moving camera pans keep real-frame sharpness)
#include <metal_stdlib>
using namespace metal;

struct FgwParams {
    int R, coarse, patch, sub;
    float lambda, zbias;
    int gx, gy;
};

kernel void fgw_luma0(texture2d<float> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 sz = float2(dst.get_width(), dst.get_height()), uv = (float2(g) + 0.5f) / sz, o = 0.25f / sz;
    float3 c = src.sample(s, uv + float2(-o.x, -o.y)).rgb + src.sample(s, uv + float2(o.x, -o.y)).rgb
             + src.sample(s, uv + float2(-o.x,  o.y)).rgb + src.sample(s, uv + float2(o.x,  o.y)).rgb;
    dst.write(float4(dot(c * 0.25f, float3(0.299f, 0.587f, 0.114f)), 0, 0, 0), g);
}

kernel void fgw_down2(texture2d<float> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 uv = (float2(g) * 2.0f + 1.0f) / float2(src.get_width(), src.get_height());
    dst.write(src.sample(s, uv), g);
}

static inline float fgw_px(texture2d<float> t, int2 q, int2 lim) { return t.read(uint2(clamp(q, int2(0), lim))).r; }

static float fgw_sad(texture2d<float> cur, texture2d<float> prev, int2 q, int2 d, int r, int2 lim) {
    float c = 0;
    for (int y = -r; y <= r; y++) for (int x = -r; x <= r; x++)
        c += fabs(fgw_px(cur, q + int2(x, y), lim) - fgw_px(prev, q + d + int2(x, y), lim));
    return c;
}

static float fgw_sad3(thread const float cp[9], texture2d<float> prev, int2 q, int2 d, int2 lim) {
    float c = 0;
    int idx = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++)
        c += fabs(cp[idx++] - fgw_px(prev, q + d + int2(x, y), lim));
    return c;
}

kernel void fgw_search(texture2d<float> cur [[texture(0)]], texture2d<float> prev [[texture(1)]], texture2d<float> coarse [[texture(2)]],
                       texture2d<float, access::write> mv [[texture(3)]], constant FgwParams &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    int2 lim = int2(cur.get_width(), cur.get_height()) - 1;
    if (g.x > uint(lim.x) || g.y > uint(lim.y)) return;
    int2 q = int2(g); int r = p.patch;
    if (r == 1) {
        float cp[9];
        int idx = 0;
        for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) cp[idx++] = fgw_px(cur, q + int2(x, y), lim);
        float2 base = 0;
        if (p.coarse) {
            float bc = fgw_sad3(cp, prev, q, int2(0), lim);
            int2 seen[10]; float seen_sad[10]; int nseen = 1;
            seen[0] = int2(0); seen_sad[0] = bc;
            int2 cl = int2(coarse.get_width(), coarse.get_height()) - 1, cq = q / 2;
            for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
                float2 v = coarse.read(uint2(clamp(cq + int2(x, y), int2(0), cl))).xy * 2.0f;
                int2 iv = int2(round(v));
                float raw_s = -1.0f;
                for (int s = 0; s < nseen; s++) if (seen[s].x == iv.x && seen[s].y == iv.y) { raw_s = seen_sad[s]; break; }
                if (raw_s < 0.0f) {
                    raw_s = fgw_sad3(cp, prev, q, iv, lim);
                    if (nseen < 10) { seen[nseen] = iv; seen_sad[nseen] = raw_s; nseen++; }
                }
                float c = raw_s + p.zbias * length(v);
                if (c < bc) { bc = c; base = v; }
            }
        }
        int2 b0 = int2(round(base)), best = b0; float bestc = 1e30f;
        float grid_sad[9];
        int gi = 0;
        for (int y = -p.R; y <= p.R; y++) for (int x = -p.R; x <= p.R; x++) {
            int2 d = b0 + int2(x, y);
            float raw_s = fgw_sad3(cp, prev, q, d, lim);
            if (p.R == 1) grid_sad[gi++] = raw_s;
            float c = raw_s + p.lambda * length(float2(x, y)) + p.zbias * length(float2(d));
            if (c < bestc) { bestc = c; best = d; }
        }
        float2 v = float2(best);
        if (p.sub) {
            auto get_sad = [&](int2 d) -> float {
                if (p.R == 1) {
                    int2 o = d - b0;
                    if (o.x >= -1 && o.x <= 1 && o.y >= -1 && o.y <= 1) return grid_sad[(o.y + 1) * 3 + (o.x + 1)];
                }
                return fgw_sad3(cp, prev, q, d, lim);
            };
            float c0 = get_sad(best);
            float cl = get_sad(best + int2(-1, 0)), cr = get_sad(best + int2(1, 0));
            float cu = get_sad(best + int2(0, -1)), cd = get_sad(best + int2(0, 1));
            float dx = cl - 2.0f * c0 + cr, dy = cu - 2.0f * c0 + cd;
            if (dx > 1e-4f) v.x += clamp(0.5f * (cl - cr) / dx, -0.5f, 0.5f);
            if (dy > 1e-4f) v.y += clamp(0.5f * (cu - cd) / dy, -0.5f, 0.5f);
        }
        mv.write(float4(v, 0, 0), g);
        return;
    }
    float2 base = 0;
    if (p.coarse) {
        float bc = fgw_sad(cur, prev, q, int2(0), r, lim);
        int2 cl = int2(coarse.get_width(), coarse.get_height()) - 1, cq = q / 2;
        for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            float2 v = coarse.read(uint2(clamp(cq + int2(x, y), int2(0), cl))).xy * 2.0f;
            float c = fgw_sad(cur, prev, q, int2(round(v)), r, lim) + p.zbias * length(v);
            if (c < bc) { bc = c; base = v; }
        }
    }
    int2 b0 = int2(round(base)), best = b0; float bestc = 1e30f;
    for (int y = -p.R; y <= p.R; y++) for (int x = -p.R; x <= p.R; x++) {
        int2 d = b0 + int2(x, y);
        float c = fgw_sad(cur, prev, q, d, r, lim) + p.lambda * length(float2(x, y)) + p.zbias * length(float2(d));
        if (c < bestc) { bestc = c; best = d; }
    }
    float2 v = float2(best);
    if (p.sub) {
        float c0 = fgw_sad(cur, prev, q, best, r, lim);
        float cl = fgw_sad(cur, prev, q, best + int2(-1, 0), r, lim), cr = fgw_sad(cur, prev, q, best + int2(1, 0), r, lim);
        float cu = fgw_sad(cur, prev, q, best + int2(0, -1), r, lim), cd = fgw_sad(cur, prev, q, best + int2(0, 1), r, lim);
        float dx = cl - 2.0f * c0 + cr, dy = cu - 2.0f * c0 + cd;
        if (dx > 1e-4f) v.x += clamp(0.5f * (cl - cr) / dx, -0.5f, 0.5f);
        if (dy > 1e-4f) v.y += clamp(0.5f * (cu - cd) / dy, -0.5f, 0.5f);
    }
    mv.write(float4(v, 0, 0), g);
}

static inline float fgw_med9(thread float *a) {
    for (int i = 0; i < 5; i++) for (int j = i + 1; j < 9; j++) if (a[j] < a[i]) { float t = a[i]; a[i] = a[j]; a[j] = t; }
    return a[4];
}

kernel void fgw_median(texture2d<float> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
    int2 lim = int2(src.get_width(), src.get_height()) - 1;
    if (g.x > uint(lim.x) || g.y > uint(lim.y)) return;
    float ax[9], ay[9]; int n = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        float2 v = src.read(uint2(clamp(int2(g) + int2(x, y), int2(0), lim))).xy;
        ax[n] = v.x; ay[n] = v.y; n++;
    }
    dst.write(float4(fgw_med9(ax), fgw_med9(ay), 0, 0), g);
}

kernel void fgw_conf(texture2d<float> cur [[texture(0)]], texture2d<float> prev [[texture(1)]], texture2d<float> mv [[texture(2)]],
                     texture2d<float, access::write> dst [[texture(3)]], device FgwParams &p [[buffer(0)]], uint2 g [[thread_position_in_grid]],
                     uint lid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
                     uint simd_id [[simdgroup_index_in_threadgroup]], uint simd_count [[simdgroups_per_threadgroup]]) {
    int2 lim = int2(cur.get_width(), cur.get_height()) - 1;
    bool in_bounds = g.x <= uint(lim.x) && g.y <= uint(lim.y);
    float2 vf = in_bounds ? mv.read(g).xy : float2(0);
    int gx_v = in_bounds ? int(clamp(vf.x, -512.0f, 512.0f) * 16.0f) : 0;
    int gy_v = in_bounds ? int(clamp(vf.y, -512.0f, 512.0f) * 16.0f) : 0;
    int sx = simd_sum(gx_v), sy = simd_sum(gy_v);
    threadgroup int tg_x[16], tg_y[16];
    if (simd_lane == 0 && simd_id < 16) { tg_x[simd_id] = sx; tg_y[simd_id] = sy; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        int tx = 0, ty = 0;
        uint sc = min(simd_count, 16u);
        for (uint i = 0; i < sc; i++) { tx += tg_x[i]; ty += tg_y[i]; }
        if (tx != 0) atomic_fetch_add_explicit((device atomic_int *)&p.gx, tx, memory_order_relaxed);
        if (ty != 0) atomic_fetch_add_explicit((device atomic_int *)&p.gy, ty, memory_order_relaxed);
    }
    if (!in_bounds) return;
    int2 d = int2(round(vf));
    float cpx[25];
    float r = 0, m = 0;
    int idx = 0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
        float cv = fgw_px(cur, int2(g) + int2(x, y), lim);
        cpx[idx++] = cv;
        m += cv;
        r += fabs(cv - fgw_px(prev, int2(g) + d + int2(x, y), lim));
    }
    r /= 25.0f;
    m /= 25.0f;
    float a = 0;
    for (int i = 0; i < 25; i++) a += fabs(cpx[i] - m);
    a /= 25.0f;
    float rel = r / (a + 0.004f + 0.02f * m), u = smoothstep(p.lambda, p.zbias, rel);
    if (p.sub > 0 && length(vf) >= 1.0f && a > 0.01f) {
        float r0 = 0;
        idx = 0;
        for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++)
            r0 += fabs(cpx[idx++] - fgw_px(prev, int2(g) + int2(x, y), lim));
        r0 /= 25.0f;
        if (r0 / (a + 0.004f + 0.02f * m) < float(p.sub) * 0.01f && r0 < 0.5f * r) u = 2.0f;
    }
    dst.write(float4(u), g);
}

kernel void fgw_pin(texture2d<float> mv [[texture(0)]], texture2d<float> cf [[texture(1)]], texture2d<float, access::write> dst [[texture(2)]], uint2 g [[thread_position_in_grid]]) {
    int2 lim = int2(mv.get_width(), mv.get_height()) - 1;
    if (g.x > uint(lim.x) || g.y > uint(lim.y)) return;
    float s = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) s = max(s, cf.read(uint2(clamp(int2(g) + int2(x, y), int2(0), lim))).r);
    dst.write(s > 1.5f ? float4(0) : mv.read(g), g);
}

static inline half fgw_lum(half4 c) { return dot(c.rgb, half3(0.299h, 0.587h, 0.114h)); }

static half4 fgw_cr(texture2d<half> t, float2 uv) {
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    float2 sz = float2(t.get_width(), t.get_height()), p = uv * sz - 0.5f, tc = floor(p) + 0.5f, f = p - floor(p);
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f)), w1 = 1.0f + f * f * (-2.5f + 1.5f * f), w2 = f * (0.5f + f * (2.0f - 1.5f * f)), w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2, o12 = w2 / w12, t0 = (tc - 1.0f) / sz, t3 = (tc + 2.0f) / sz, t12 = (tc + o12) / sz;
    // 5-tap Catmull-Rom (Jimenez): omits the 4 outer corners (~1% total weight) and renormalizes.
    half wy0 = half(w12.x * w0.y), wx0 = half(w0.x * w12.y), wc = half(w12.x * w12.y), wx3 = half(w3.x * w12.y), wy3 = half(w12.x * w3.y);
    half4 r = t.sample(s, float2(t12.x, t0.y))  * wy0
            + t.sample(s, float2(t0.x,  t12.y)) * wx0
            + t.sample(s, float2(t12.x, t12.y)) * wc
            + t.sample(s, float2(t3.x,  t12.y)) * wx3
            + t.sample(s, float2(t12.x, t3.y))  * wy3;
    return max(r / (wy0 + wx0 + wc + wx3 + wy3), half4(0.0h));
}

kernel void fgw_pick(texture2d<half> a [[texture(0)]], texture2d<half> b [[texture(1)]], texture2d<float> mv [[texture(2)]],
                     texture2d<float, access::write> dst [[texture(3)]], constant FgwParams &q [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    constexpr sampler sn(filter::nearest, address::clamp_to_edge, coord::normalized);
    float2 msz = float2(mv.get_width(), mv.get_height()), uv = (float2(g) + 0.5f) / float2(dst.get_width(), dst.get_height());
    float2 px1 = 1.0f / float2(a.get_width(), a.get_height());
    float n = msz.x * msz.y;
    float2 best_v = 0; float best = 1e9f;
    float2 cv[11]; float ce[11]; int nc = 0;
    float2 gmean = float2(q.gx, q.gy) / 16.0f / n / msz;
    for (int i = 0; i < 11; i++) {
        float2 v = i == 0 ? float2(0) : i == 1 ? gmean
                 : mv.sample(sn, uv + float2((i - 2) % 3 - 1, (i - 2) / 3 - 1) / msz).xy / msz;
        float e = -1.0f;
        for (int j = 0; j < nc; j++) {
            float2 dv = v - cv[j];
            if (dot(dv, dv) < 1e-10f) { e = ce[j]; break; }
        }
        if (e < 0.0f) {
            float2 h = 0.5f * v; half eh = 0.0h;
            for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
                float2 o = float2(x, y) * px1 * 1.5f;
                eh += fabs(fgw_lum(a.sample(s, uv + h + o)) - fgw_lum(b.sample(s, uv - h + o)));
            }
            e = float(eh);
            cv[nc] = v; ce[nc] = e; nc++;
        }
        float w = e * (i == 0 ? 0.98f : i == 6 ? 0.95f : 1.0f);
        if (w < best) { best = w; best_v = v; }
        if (i == 0 && e < 1e-6f) { dst.write(float4(0, 0, 0, 0), g); return; }
    }
    dst.write(float4(best_v, best / 9.0f, 0), g);
}

kernel void fgw_interp(texture2d<half> a [[texture(0)]], texture2d<half> b [[texture(1)]], texture2d<float> ms [[texture(2)]],
                       texture2d<half, access::write> dst [[texture(3)]], texture2d<half> p2 [[texture(4)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    half4 cb0 = b.read(g);
    half3 ca0 = a.read(g).rgb;
    half3 da = fabs(cb0.rgb - ca0), db = fabs(ca0 - p2.read(g).rgb);
    half3 dm = max(da, db);
    if (max(dm.x, max(dm.y, dm.z)) <= half(2.5f / 255.0f)) { dst.write(cb0, g); return; }
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    constexpr sampler sn(filter::nearest, address::clamp_to_edge, coord::normalized);
    float2 dsz = float2(dst.get_width(), dst.get_height()), uv = (float2(g) + 0.5f) / dsz, px1 = 1.0f / dsz;
    float2 msz = float2(ms.get_width(), ms.get_height()), p = uv * msz - 0.5f, b0 = (floor(p) + 0.5f) / msz;
    float2 hs[4];
    hs[0] = 0.5f * ms.sample(sn, b0).xy;
    hs[1] = 0.5f * ms.sample(sn, b0 + float2(1.0f, 0.0f) / msz).xy;
    hs[2] = 0.5f * ms.sample(sn, b0 + float2(0.0f, 1.0f) / msz).xy;
    hs[3] = 0.5f * ms.sample(sn, b0 + float2(1.0f, 1.0f) / msz).xy;
    float2 d01 = hs[1] - hs[0], d02 = hs[2] - hs[0], d03 = hs[3] - hs[0];
    float2 h = hs[0];
    if (dot(d01, d01) >= 1e-10f || dot(d02, d02) >= 1e-10f || dot(d03, d03) >= 1e-10f) {
        half best = half(1e4h);
        for (int i = 0; i < 4; i++) {
            float2 hh = hs[i];
            bool dup = false;
            for (int j = 0; j < i; j++) { float2 dd = hh - hs[j]; if (dot(dd, dd) < 1e-10f) { dup = true; break; } }
            if (dup) continue;
            half e = 0.0h;
            e += fabs(fgw_lum(a.sample(s, uv + hh)) - fgw_lum(b.sample(s, uv - hh)));
            e += fabs(fgw_lum(a.sample(s, uv + hh + float2(-px1.x, 0))) - fgw_lum(b.sample(s, uv - hh + float2(-px1.x, 0))));
            e += fabs(fgw_lum(a.sample(s, uv + hh + float2( px1.x, 0))) - fgw_lum(b.sample(s, uv - hh + float2( px1.x, 0))));
            e += fabs(fgw_lum(a.sample(s, uv + hh + float2(0, -px1.y))) - fgw_lum(b.sample(s, uv - hh + float2(0, -px1.y))));
            e += fabs(fgw_lum(a.sample(s, uv + hh + float2(0,  px1.y))) - fgw_lum(b.sample(s, uv - hh + float2(0,  px1.y))));
            if (e < best) { best = e; h = hh; }
        }
    }
    half4 cb = dot(h, h) < 1e-12f ? cb0 : fgw_cr(b, uv - h);
    float2 d1 = px1 * 0.75f, d2 = float2(d1.x, -d1.y);
    half4 la = 0.25h * (a.sample(s, uv + h + d1) + a.sample(s, uv + h - d1) + a.sample(s, uv + h + d2) + a.sample(s, uv + h - d2));
    half4 lb = 0.25h * (b.sample(s, uv - h + d1) + b.sample(s, uv - h - d1) + b.sample(s, uv - h + d2) + b.sample(s, uv - h - d2));
    dst.write(max(0.5h * (la + lb) + (cb - lb), half4(0.0h)), g);
}
