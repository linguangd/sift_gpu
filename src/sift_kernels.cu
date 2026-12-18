// ============================================================
//  SIFT CUDA kernels  (compiled at runtime by NVRTC)
//  All buffers are single-precision, row-major, values in [0,1].
//  Compile-time switches (ablation):
//    USE_SMEM      : tile the separable filter / extrema window in shared memory
//    USE_LDG       : read-only data cache (__ldg) for global loads
//    FUSE_DOG      : fuse DoG subtraction into the vertical blur pass
//    DESC_NEAREST  : descriptor without trilinear interpolation
//    BLOCK_W/BLOCK_H : thread block shape
// ============================================================

#ifndef BLOCK_W
#define BLOCK_W 32
#endif
#ifndef BLOCK_H
#define BLOCK_H 8
#endif
#ifndef DESC_TPB
#define DESC_TPB 1
#endif

#define MAXR 16
#define MAXL 8

struct RawKp { float x, y, sigma, resp; int octave, layer; };
struct OriKp { float x, y, sigma, angle; int octave, layer, src; };

#ifdef USE_LDG
#define LD(p, i) __ldg((p) + (i))
#else
#define LD(p, i) ((p)[i])
#endif

__device__ __forceinline__ float clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

// ------------------------------------------------------------
// 1. colour -> gray
// ------------------------------------------------------------
extern "C" __global__ void k_gray(const unsigned char* __restrict__ bgr, float* __restrict__ out,
                                  int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = (y * w + x) * 3;
    out[y * w + x] = (0.114f * bgr[i] + 0.587f * bgr[i + 1] + 0.299f * bgr[i + 2]) * (1.f / 255.f);
}

// ------------------------------------------------------------
// 2. bilinear x2 up-sampling
// ------------------------------------------------------------
extern "C" __global__ void k_upsample(const float* __restrict__ src, float* __restrict__ dst,
                                      int w, int h, int dw, int dh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float sx = (x + 0.5f) * 0.5f - 0.5f;
    float sy = (y + 0.5f) * 0.5f - 0.5f;
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    float fx = sx - x0, fy = sy - y0;
    int x1 = x0 + 1 < w ? x0 + 1 : w - 1;
    int y1 = y0 + 1 < h ? y0 + 1 : h - 1;
    x0 = x0 > 0 ? x0 : 0;
    y0 = y0 > 0 ? y0 : 0;
    float v00 = LD(src, y0 * w + x0), v01 = LD(src, y0 * w + x1);
    float v10 = LD(src, y1 * w + x0), v11 = LD(src, y1 * w + x1);
    dst[y * dw + x] = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
}

// ------------------------------------------------------------
// 2b. 2x2 box down-sampling (octave transition)
// ------------------------------------------------------------
extern "C" __global__ void k_down(const float* __restrict__ src, float* __restrict__ dst,
                                  int w, int h, int dw, int dh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    int sx = 2 * x, sy = 2 * y;
    float s = LD(src, sy * w + sx) + LD(src, sy * w + sx + 1) +
              LD(src, (sy + 1) * w + sx) + LD(src, (sy + 1) * w + sx + 1);
    dst[y * dw + x] = 0.25f * s;
}

// ------------------------------------------------------------
// 3a. separable horizontal blur
// ------------------------------------------------------------
extern "C" __global__ void k_gauss_h(const float* __restrict__ src, float* __restrict__ dst,
                                     int w, int h, int R, const float* __restrict__ co) {
#ifdef USE_SMEM
    __shared__ float sh[BLOCK_H][64];
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx0 = blockIdx.x * BLOCK_W, gy = blockIdx.y * BLOCK_H + ty;
    for (int i = tx; i < 64; i += BLOCK_W) {
        int sx = gx0 - R + i;
        sx = sx < 0 ? 0 : (sx >= w ? w - 1 : sx);
        sh[ty][i] = (gy < h) ? LD(src, gy * w + sx) : 0.f;
    }
    __syncthreads();
    int gx = gx0 + tx;
    if (gx >= w || gy >= h) return;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k <= 2 * R; ++k) s += co[k] * sh[ty][tx + k];
    dst[gy * w + gx] = s;
#else
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= w || gy >= h) return;
    int base = gy * w;
    float s = 0.f;
    for (int k = -R; k <= R; ++k) {
        int sx = gx + k;
        sx = sx < 0 ? 0 : (sx >= w ? w - 1 : sx);
        s += co[k + R] * LD(src, base + sx);
    }
    dst[base + gx] = s;
#endif
}

// ------------------------------------------------------------
// 3b. separable vertical blur (optionally fused with DoG)
// ------------------------------------------------------------
extern "C" __global__ void k_gauss_v(const float* __restrict__ src, float* __restrict__ dst,
                                     int w, int h, int R, const float* __restrict__ co) {
#ifdef USE_SMEM
    __shared__ float sh[BLOCK_H + 2 * MAXR][BLOCK_W];
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * BLOCK_W + tx;
    int gy0 = blockIdx.y * BLOCK_H;
    for (int j = ty; j < BLOCK_H + 2 * R; j += BLOCK_H) {
        int sy = gy0 - R + j;
        sy = sy < 0 ? 0 : (sy >= h ? h - 1 : sy);
        sh[j][tx] = (gx < w) ? LD(src, sy * w + gx) : 0.f;
    }
    __syncthreads();
    int gy = gy0 + ty;
    if (gx >= w || gy >= h) return;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k <= 2 * R; ++k) s += co[k] * sh[ty + k][tx];
    dst[gy * w + gx] = s;
#else
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= w || gy >= h) return;
    float s = 0.f;
    for (int k = -R; k <= R; ++k) {
        int sy = gy + k;
        sy = sy < 0 ? 0 : (sy >= h ? h - 1 : sy);
        s += co[k + R] * LD(src, sy * w + gx);
    }
    dst[gy * w + gx] = s;
#endif
}

// same as above but also emits  dog = dst - vprev
extern "C" __global__ void k_gauss_v_dog(const float* __restrict__ src, float* __restrict__ dst,
                                         const float* __restrict__ vprev, float* __restrict__ dog,
                                         int w, int h, int R, const float* __restrict__ co) {
#ifdef USE_SMEM
    __shared__ float sh[BLOCK_H + 2 * MAXR][BLOCK_W];
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * BLOCK_W + tx;
    int gy0 = blockIdx.y * BLOCK_H;
    for (int j = ty; j < BLOCK_H + 2 * R; j += BLOCK_H) {
        int sy = gy0 - R + j;
        sy = sy < 0 ? 0 : (sy >= h ? h - 1 : sy);
        sh[j][tx] = (gx < w) ? LD(src, sy * w + gx) : 0.f;
    }
    __syncthreads();
    int gy = gy0 + ty;
    if (gx >= w || gy >= h) return;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k <= 2 * R; ++k) s += co[k] * sh[ty + k][tx];
    int id = gy * w + gx;
    dst[id] = s;
    dog[id] = s - LD(vprev, id);
#else
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= w || gy >= h) return;
    float s = 0.f;
    for (int k = -R; k <= R; ++k) {
        int sy = gy + k;
        sy = sy < 0 ? 0 : (sy >= h ? h - 1 : sy);
        s += co[k + R] * LD(src, sy * w + gx);
    }
    int id = gy * w + gx;
    dst[id] = s;
    dog[id] = s - LD(vprev, id);
#endif
}

// ------------------------------------------------------------
// 4. DoG (separate pass, used when FUSE_DOG is off)
// ------------------------------------------------------------
extern "C" __global__ void k_dog(const float* __restrict__ a, const float* __restrict__ b,
                                 float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = LD(b, i) - LD(a, i);
}

// ------------------------------------------------------------
// 6. scale-space extrema with sub-pixel / edge refinement
// ------------------------------------------------------------
struct Cube { float v[3][3][3]; };

__device__ __forceinline__ bool load_cube(const float* p0, const float* p1, const float* p2,
                                          int w, int x, int y, Cube& c) {
    int base = y * w + x;
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int off = (i - 1) * w + (j - 1);
            c.v[0][i][j] = LD(p0, base + off);
            c.v[1][i][j] = LD(p1, base + off);
            c.v[2][i][j] = LD(p2, base + off);
        }
    return true;
}

extern "C" __global__ void k_extrema(const float* __restrict__ d0, const float* __restrict__ d1,
                                     const float* __restrict__ d2, int w, int h,
                                     float thr, float edge_thr, int layer, float sigma,
                                     int octave, RawKp* __restrict__ out, int* __restrict__ cnt,
                                     int maxKp) {
    int gx = blockIdx.x * BLOCK_W + threadIdx.x;
    int gy = blockIdx.y * BLOCK_H + threadIdx.y;
    if (gx < 1 || gy < 1 || gx >= w - 1 || gy >= h - 1) return;

    Cube c;
    load_cube(d0, d1, d2, w, gx, gy, c);
    float val = c.v[1][1][1];
    if (fabsf(val) <= thr) return;

    bool ismax = true, ismin = true;
#pragma unroll
    for (int l = 0; l < 3; ++l)
#pragma unroll
        for (int i = 0; i < 3; ++i)
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (l == 1 && i == 1 && j == 1) continue;
                float v = c.v[l][i][j];
                if (v >= val) ismax = false;
                if (v <= val) ismin = false;
            }
    if (!ismax && !ismin) return;

    // ---- sub-pixel refinement (quadratic fit, up to 5 re-centring steps)
    float xi = (float)gx, yi = (float)gy;
    float off[3] = {0.f, 0.f, 0.f};
    float H00 = 0, H11 = 0, H22 = 0, H01 = 0, H02 = 0, H12 = 0;
    float g0 = 0, g1 = 0, g2 = 0, contr = val;
    for (int it = 0; it < 5; ++it) {
        int cx = (int)(xi + 0.5f), cy = (int)(yi + 0.5f);
        if (cx < 1 || cy < 1 || cx >= w - 1 || cy >= h - 1) return;
        Cube q;
        load_cube(d0, d1, d2, w, cx, cy, q);
        g0 = 0.5f * (q.v[1][1][2] - q.v[1][1][0]);
        g1 = 0.5f * (q.v[1][2][1] - q.v[1][0][1]);
        g2 = 0.5f * (q.v[2][1][1] - q.v[0][1][1]);
        H00 = q.v[1][1][2] + q.v[1][1][0] - 2.f * q.v[1][1][1];
        H11 = q.v[1][2][1] + q.v[1][0][1] - 2.f * q.v[1][1][1];
        H22 = q.v[2][1][1] + q.v[0][1][1] - 2.f * q.v[1][1][1];
        H01 = 0.25f * (q.v[1][2][2] - q.v[1][2][0] - q.v[1][0][2] + q.v[1][0][0]);
        H02 = 0.25f * (q.v[2][1][2] - q.v[2][1][0] - q.v[0][1][2] + q.v[0][1][0]);
        H12 = 0.25f * (q.v[2][2][1] - q.v[2][0][1] - q.v[0][2][1] + q.v[0][0][1]);
        float A = H00 * H11 - H01 * H01;
        float B = H00 * H22 - H02 * H02;
        float C = H11 * H22 - H12 * H12;
        float D = -H00 * H12 + H01 * H02;
        float E = -H11 * H02 + H01 * H12;
        float F = -H22 * H01 + H02 * H12;
        float det = H00 * C + H01 * F + H02 * E;  // det of H
        if (fabsf(det) < 1e-12f) return;
        float inv = 1.f / det;
        //  off = -H^-1 * g   (adjugate form)
        off[0] = -inv * (C * g0 + F * g1 + E * g2);
        off[1] = -inv * (F * g0 + B * g1 + D * g2);
        off[2] = -inv * (E * g0 + D * g1 + A * g2);
        contr = q.v[1][1][1] + 0.5f * (g0 * off[0] + g1 * off[1] + g2 * off[2]);
        if (fabsf(off[0]) < 0.6f && fabsf(off[1]) < 0.6f && fabsf(off[2]) < 0.6f) break;
        xi += off[0];
        yi += off[1];
    }
    if (fabsf(off[0]) > 0.6f || fabsf(off[1]) > 0.6f || fabsf(off[2]) > 0.6f) return;
    if (fabsf(contr) < thr) return;

    // ---- eliminate edge responses
    float tr = H00 + H11;
    float det2 = H00 * H11 - H01 * H01;
    if (det2 <= 0.f) return;
    float er = tr * tr / det2;
    float eth = (edge_thr + 1.f) * (edge_thr + 1.f) / edge_thr;
    if (er >= eth) return;

    int idx = atomicAdd(cnt, 1);
    if (idx >= maxKp) return;
    RawKp k;
    k.x = xi + off[0];
    k.y = yi + off[1];
    k.sigma = sigma;
    k.resp = fabsf(contr);
    k.octave = octave;
    k.layer = layer;
    out[idx] = k;
}

// ------------------------------------------------------------
// 7. orientation assignment (36-bin gradient histogram)
// ------------------------------------------------------------
extern "C" __global__ void k_orient(const RawKp* __restrict__ in, int n,
                                    const float* const* gp, const int* gws, const int* ghs,
                                    OriKp* __restrict__ out, int* __restrict__ cnt, int maxKp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    RawKp k = in[i];
    const float* img = gp[k.octave * MAXL + k.layer];
    int w = gws[k.octave], h = ghs[k.octave];
    int cx = (int)(k.x + 0.5f), cy = (int)(k.y + 0.5f);
    float sigma = k.sigma;
    int r = (int)(4.5f * sigma + 0.5f);
    float s2 = 2.f * (1.5f * sigma) * (1.5f * sigma);
    float hist[36];
#pragma unroll
    for (int b = 0; b < 36; ++b) hist[b] = 0.f;
    for (int dy = -r; dy <= r; ++dy) {
        int yy = cy + dy;
        if (yy < 1 || yy >= h - 1) continue;
        for (int dx = -r; dx <= r; ++dx) {
            int xx = cx + dx;
            if (xx < 1 || xx >= w - 1) continue;
            float gx = LD(img, yy * w + xx + 1) - LD(img, yy * w + xx - 1);
            float gy = LD(img, (yy + 1) * w + xx) - LD(img, (yy - 1) * w + xx);
            float m = sqrtf(gx * gx + gy * gy);
            if (m < 1e-7f) continue;
            float a = atan2f(gy, gx) * 57.29577951f;  // 180/pi
            if (a < 0.f) a += 360.f;
            float wgt = m * expf(-(float)(dx * dx + dy * dy) / s2);
            float b = a * 0.1f;  // /36*360
            int b0 = (int)b;
            float f = b - b0;
            hist[b0 % 36] += wgt * (1.f - f);
            hist[(b0 + 1) % 36] += wgt * f;
        }
    }
    // circular smoothing
    for (int it = 0; it < 3; ++it) {
        float tmp[36];
#pragma unroll
        for (int b = 0; b < 36; ++b)
            tmp[b] = 0.25f * hist[(b + 35) % 36] + 0.5f * hist[b] + 0.25f * hist[(b + 1) % 36];
#pragma unroll
        for (int b = 0; b < 36; ++b) hist[b] = tmp[b];
    }
    float hmax = 0.f;
#pragma unroll
    for (int b = 0; b < 36; ++b) if (hist[b] > hmax) hmax = hist[b];
    if (hmax <= 0.f) return;
    for (int b = 0; b < 36; ++b) {
        float v = hist[b];
        if (v < 0.8f * hmax) continue;
        float l = hist[(b + 35) % 36], rr = hist[(b + 1) % 36];
        if (!(v > l && v >= rr)) continue;
        float denom = l - 2.f * v + rr;
        float d = (fabsf(denom) > 1e-12f) ? 0.5f * (l - rr) / denom : 0.f;
        if (d > 0.5f) d = 0.5f;
        if (d < -0.5f) d = -0.5f;
        float ang = (b + d + 0.5f) * 10.f;  // 360/36
        if (ang < 0.f) ang += 360.f;
        if (ang >= 360.f) ang -= 360.f;
        int idx = atomicAdd(cnt, 1);
        if (idx >= maxKp) return;
        OriKp o;
        o.x = k.x; o.y = k.y; o.sigma = sigma; o.angle = ang;
        o.octave = k.octave; o.layer = k.layer; o.src = i;
        out[idx] = o;
    }
}

// ------------------------------------------------------------
// 7b. warp-cooperative orientation (1 warp / keypoint, 36-bin hist in smem)
// ------------------------------------------------------------
extern "C" __global__ void k_orient_warp(const RawKp* __restrict__ in, int n,
                                         const float* const* gp, const int* gws, const int* ghs,
                                         OriKp* __restrict__ out, int* __restrict__ cnt, int maxKp) {
    __shared__ float sm[8][36];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = tid >> 5, lane = tid & 31, wid = threadIdx.x >> 5;
    if (i >= n) return;
    for (int b = lane; b < 36; b += 32) sm[wid][b] = 0.f;
    __syncwarp();

    RawKp k = in[i];
    const float* img = gp[k.octave * MAXL + k.layer];
    int w = gws[k.octave], h = ghs[k.octave];
    int cx = (int)(k.x + 0.5f), cy = (int)(k.y + 0.5f);
    float sigma = k.sigma;
    int r = (int)(4.5f * sigma + 0.5f);
    float s2 = 2.f * (1.5f * sigma) * (1.5f * sigma);
    for (int dy = -r; dy <= r; ++dy) {
        int yy = cy + dy;
        if (yy < 1 || yy >= h - 1) continue;
        for (int dx = -r + lane; dx <= r; dx += 32) {
            int xx = cx + dx;
            if (xx < 1 || xx >= w - 1) continue;
            float gx = LD(img, yy * w + xx + 1) - LD(img, yy * w + xx - 1);
            float gy = LD(img, (yy + 1) * w + xx) - LD(img, (yy - 1) * w + xx);
            float m = sqrtf(gx * gx + gy * gy);
            if (m < 1e-7f) continue;
            float a = atan2f(gy, gx) * 57.29577951f;
            if (a < 0.f) a += 360.f;
            float wgt = m * expf(-(float)(dx * dx + dy * dy) / s2);
            float b = a * 0.1f;
            int b0 = (int)b;
            float fr = b - b0;
            atomicAdd(&sm[wid][b0 % 36], wgt * (1.f - fr));
            atomicAdd(&sm[wid][(b0 + 1) % 36], wgt * fr);
        }
    }
    __syncwarp();
    if (lane != 0) return;
    float hist[36];
    for (int b = 0; b < 36; ++b) hist[b] = sm[wid][b];
    for (int it = 0; it < 3; ++it) {
        float tmp[36];
        for (int b = 0; b < 36; ++b)
            tmp[b] = 0.25f * hist[(b + 35) % 36] + 0.5f * hist[b] + 0.25f * hist[(b + 1) % 36];
        for (int b = 0; b < 36; ++b) hist[b] = tmp[b];
    }
    float hmax = 0.f;
    for (int b = 0; b < 36; ++b) if (hist[b] > hmax) hmax = hist[b];
    if (hmax <= 0.f) return;
    for (int b = 0; b < 36; ++b) {
        float v = hist[b];
        if (v < 0.8f * hmax) continue;
        float l = hist[(b + 35) % 36], rr = hist[(b + 1) % 36];
        if (!(v > l && v >= rr)) continue;
        float denom = l - 2.f * v + rr;
        float d = (fabsf(denom) > 1e-12f) ? 0.5f * (l - rr) / denom : 0.f;
        if (d > 0.5f) d = 0.5f;
        if (d < -0.5f) d = -0.5f;
        float ang = (b + d + 0.5f) * 10.f;
        if (ang < 0.f) ang += 360.f;
        if (ang >= 360.f) ang -= 360.f;
        int idx = atomicAdd(cnt, 1);
        if (idx >= maxKp) return;
        OriKp o;
        o.x = k.x; o.y = k.y; o.sigma = sigma; o.angle = ang;
        o.octave = k.octave; o.layer = k.layer; o.src = i;
        out[idx] = o;
    }
}

// ------------------------------------------------------------
// 8b. warp-cooperative descriptor (1 warp / keypoint, 128-bin hist in smem)
// ------------------------------------------------------------
extern "C" __global__ void k_desc_warp(const OriKp* __restrict__ kps, int n,
                                       const float* const* gp, const int* gws, const int* ghs,
                                       float* __restrict__ desc) {
    __shared__ float sm[8][128];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = tid >> 5, lane = tid & 31, wid = threadIdx.x >> 5;
    if (i >= n) return;
    for (int t = lane; t < 128; t += 32) sm[wid][t] = 0.f;
    __syncwarp();

    OriKp k = kps[i];
    const float* img = gp[k.octave * MAXL + k.layer];
    int w = gws[k.octave], h = ghs[k.octave];
    float sigma = k.sigma;
    float hist_width = 3.f * sigma;
    float radius = hist_width * 1.41421356f * 2.5f;
    int r = (int)(radius + 0.5f);
    float cos_t = cosf(k.angle * 0.0174532925f);
    float sin_t = sinf(k.angle * 0.0174532925f);
    int cx = (int)(k.x + 0.5f), cy = (int)(k.y + 0.5f);
    float wden = 8.f;

    for (int dy = -r; dy <= r; ++dy) {
        int yy = cy + dy;
        if (yy < 1 || yy >= h - 1) continue;
        for (int dx = -r + lane; dx <= r; dx += 32) {
            int xx = cx + dx;
            if (xx < 1 || xx >= w - 1) continue;
            float c_rot = (dx * cos_t + dy * sin_t) / hist_width;
            float r_rot = (-dx * sin_t + dy * cos_t) / hist_width;
            if (!(fabsf(c_rot) <= 2.5f) || !(fabsf(r_rot) <= 2.5f)) continue;
            float gx = LD(img, yy * w + xx + 1) - LD(img, yy * w + xx - 1);
            float gy = LD(img, (yy + 1) * w + xx) - LD(img, (yy - 1) * w + xx);
            float mag = sqrtf(gx * gx + gy * gy);
            if (mag < 1e-7f) continue;
            float ang = atan2f(gy, gx) * 57.29577951f - k.angle;
            if (ang < 0.f) ang += 360.f;
            if (ang >= 360.f) ang -= 360.f;
            float wgt = mag * expf(-(r_rot * r_rot + c_rot * c_rot) / wden);
            float obin = ang * 0.02222222f;
            float rbin = r_rot + 1.5f;
            float cbin = c_rot + 1.5f;
            int r0 = (int)floorf(rbin), c0 = (int)floorf(cbin); int o0 = (int)obin; if ((unsigned)o0 > 7u) o0 = 0;
            float dr = rbin - r0, dc = cbin - c0, dob = obin - o0;
            if (r0 < 0) { r0 = 0; dr = 1.f; }
            if (r0 > 2) { r0 = 2; dr = 1.f; }
            if (c0 < 0) { c0 = 0; dc = 1.f; }
            if (c0 > 2) { c0 = 2; dc = 1.f; }
            int o1 = (o0 + 1) & 7;
            int i0 = (r0 * 4 + c0) * 8;
            int i1 = ((r0 + 1) * 4 + c0) * 8;
            atomicAdd(&sm[wid][i0 + o0], wgt * (1 - dr) * (1 - dc) * (1 - dob));
            atomicAdd(&sm[wid][i0 + o1], wgt * (1 - dr) * (1 - dc) * dob);
            atomicAdd(&sm[wid][i0 + 8 + o0], wgt * (1 - dr) * dc * (1 - dob));
            atomicAdd(&sm[wid][i0 + 8 + o1], wgt * (1 - dr) * dc * dob);
            atomicAdd(&sm[wid][i1 + o0], wgt * dr * (1 - dc) * (1 - dob));
            atomicAdd(&sm[wid][i1 + o1], wgt * dr * (1 - dc) * dob);
            atomicAdd(&sm[wid][i1 + 8 + o0], wgt * dr * dc * (1 - dob));
            atomicAdd(&sm[wid][i1 + 8 + o1], wgt * dr * dc * dob);
        }
    }
    __syncwarp();
    float* d = desc + (long)i * 128;
    float part = 0.f;
    for (int t = lane; t < 128; t += 32) part += sm[wid][t] * sm[wid][t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffff, part, off);
    float nrm = 1.f / (sqrtf(__shfl_sync(0xffffffff, part, 0)) + 1e-7f);
    for (int t = lane; t < 128; t += 32) {
        float v = sm[wid][t] * nrm;
        if (v > 0.2f) v = 0.2f;
        sm[wid][t] = v;
    }
    __syncwarp();
    part = 0.f;
    for (int t = lane; t < 128; t += 32) part += sm[wid][t] * sm[wid][t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffff, part, off);
    nrm = 1.f / (sqrtf(__shfl_sync(0xffffffff, part, 0)) + 1e-7f);
    for (int t = lane; t < 128; t += 32) d[t] = sm[wid][t] * nrm;
}

// ------------------------------------------------------------
// 8. descriptor (4x4x8, trilinear, clip-0.2, renormalise)
// ------------------------------------------------------------
extern "C" __global__ void k_desc(const OriKp* __restrict__ kps, int n,
                                  const float* const* gp, const int* gws, const int* ghs,
                                  float* __restrict__ desc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    OriKp k = kps[i];
    const float* img = gp[k.octave * MAXL + k.layer];
    int w = gws[k.octave], h = ghs[k.octave];
    float hist[128];
#pragma unroll
    for (int t = 0; t < 128; ++t) hist[t] = 0.f;

    float sigma = k.sigma;
    float hist_width = 3.f * sigma;
    float radius = hist_width * 1.41421356f * 2.5f;
    int r = (int)(radius + 0.5f);
    float cos_t = cosf(k.angle * 0.0174532925f);
    float sin_t = sinf(k.angle * 0.0174532925f);
    int cx = (int)(k.x + 0.5f), cy = (int)(k.y + 0.5f);
    float wsigma = 0.5f * 4.f;  // sigma_w in bin units
    float wden = 2.f * wsigma * wsigma;

    for (int dy = -r; dy <= r; ++dy) {
        int yy = cy + dy;
        if (yy < 1 || yy >= h - 1) continue;
        for (int dx = -r; dx <= r; ++dx) {
            int xx = cx + dx;
            if (xx < 1 || xx >= w - 1) continue;
            float c_rot = (dx * cos_t + dy * sin_t) / hist_width;
            float r_rot = (-dx * sin_t + dy * cos_t) / hist_width;
            if (!(fabsf(c_rot) <= 2.5f) || !(fabsf(r_rot) <= 2.5f)) continue;
            float gx = LD(img, yy * w + xx + 1) - LD(img, yy * w + xx - 1);
            float gy = LD(img, (yy + 1) * w + xx) - LD(img, (yy - 1) * w + xx);
            float mag = sqrtf(gx * gx + gy * gy);
            if (mag < 1e-7f) continue;
            float ang = atan2f(gy, gx) * 57.29577951f - k.angle;
            if (ang < 0.f) ang += 360.f;
            if (ang >= 360.f) ang -= 360.f;
            float wgt = mag * expf(-(r_rot * r_rot + c_rot * c_rot) / wden);
            float obin = ang * 0.02222222f;  // 8 bins (angle/45)
            float rbin = r_rot + 2.f - 0.5f;
            float cbin = c_rot + 2.f - 0.5f;
            int r0 = (int)floorf(rbin), c0 = (int)floorf(cbin); int o0 = (int)obin; if ((unsigned)o0 > 7u) o0 = 0;
#ifdef DESC_NEAREST
            int rb = (int)(rbin + 0.5f), cb = (int)(cbin + 0.5f), ob = (int)(obin + 0.5f) % 8;
            if (rb < 0 || rb > 3 || cb < 0 || cb > 3) continue;
            hist[rb * 32 + cb * 8 + ob] += wgt;
#else
            float dr = rbin - r0, dc = cbin - c0, dob = obin - o0;
            if (r0 < 0) { r0 = 0; dr = 1.f; }
            if (r0 > 2) { r0 = 2; dr = 1.f; }
            if (c0 < 0) { c0 = 0; dc = 1.f; }
            if (c0 > 2) { c0 = 2; dc = 1.f; }
            int o1 = (o0 + 1) & 7;
            float w000 = wgt * (1 - dr) * (1 - dc) * (1 - dob);
            float w001 = wgt * (1 - dr) * (1 - dc) * dob;
            float w010 = wgt * (1 - dr) * dc * (1 - dob);
            float w011 = wgt * (1 - dr) * dc * dob;
            float w100 = wgt * dr * (1 - dc) * (1 - dob);
            float w101 = wgt * dr * (1 - dc) * dob;
            float w110 = wgt * dr * dc * (1 - dob);
            float w111 = wgt * dr * dc * dob;
            int i0 = (r0 * 4 + c0) * 8;
            int i1 = ((r0 + 1) * 4 + c0) * 8;
            hist[i0 + o0] += w000; hist[i0 + o1] += w001;
            hist[i0 + 8 + o0] += w010; hist[i0 + 8 + o1] += w011;
            hist[i1 + o0] += w100; hist[i1 + o1] += w101;
            hist[i1 + 8 + o0] += w110; hist[i1 + 8 + o1] += w111;
#endif
        }
    }
    float* d = desc + (long)i * 128;
    float nrm = 0.f;
#pragma unroll
    for (int t = 0; t < 128; ++t) nrm += hist[t] * hist[t];
    nrm = 1.f / (sqrtf(nrm) + 1e-7f);
#pragma unroll
    for (int t = 0; t < 128; ++t) {
        float v = hist[t] * nrm;
        v = clamp01(v);
        if (v > 0.2f) v = 0.2f;
        d[t] = v;
    }
    float nrm2 = 0.f;
#pragma unroll
    for (int t = 0; t < 128; ++t) nrm2 += d[t] * d[t];
    nrm2 = 1.f / (sqrtf(nrm2) + 1e-7f);
#pragma unroll
    for (int t = 0; t < 128; ++t) d[t] *= nrm2;
}