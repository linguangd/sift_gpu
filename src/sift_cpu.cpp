#include "sift.h"
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

static bool g_omp = true;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Img {
    int w = 0, h = 0;
    std::vector<float> d;
    void create(int W, int H) { w = W; h = H; d.assign((size_t)W * H, 0.f); }
    float* row(int y) { return d.data() + (size_t)y * w; }
    const float* row(int y) const { return d.data() + (size_t)y * w; }
};

static void gaussian_coeffs(float sigma, std::vector<float>& c, int& r) {
    r = (int)(4.f * sigma + 0.5f);
    if (r < 1) r = 1;
    if (r > 16) r = 16;
    c.assign(2 * r + 1, 0.f);
    float s = 0.f;
    for (int i = -r; i <= r; ++i) {
        float v = expf(-(float)(i * i) / (2.f * sigma * sigma));
        c[i + r] = v;
        s += v;
    }
    for (auto& v : c) v /= s;
}

static void blur_sep(const Img& src, Img& dst, float sigma) {
    std::vector<float> c;
    int r;
    gaussian_coeffs(sigma, c, r);
    Img tmp;
    tmp.create(src.w, src.h);
    const int w = src.w, h = src.h;
#pragma omp parallel for if (g_omp && w * h > 200000) schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* s = src.row(y);
        float* o = tmp.row(y);
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int k = -r; k <= r; ++k) {
                int xx = x + k;
                xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                acc += c[k + r] * s[xx];
            }
            o[x] = acc;
        }
    }
    dst.create(w, h);
#pragma omp parallel for if (g_omp && w * h > 200000) schedule(static)
    for (int y = 0; y < h; ++y) {
        float* o = dst.row(y);
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int k = -r; k <= r; ++k) {
                int yy = y + k;
                yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                acc += c[k + r] * tmp.row(yy)[x];
            }
            o[x] = acc;
        }
    }
}

static void upsample2(const Img& src, Img& dst) {
    dst.create(src.w * 2, src.h * 2);
    const int w = src.w, h = src.h;
#pragma omp parallel for if (g_omp && w * h > 200000)
    for (int y = 0; y < dst.h; ++y) {
        float sy = (y + 0.5f) * 0.5f - 0.5f;
        int y0 = (int)floorf(sy);
        float fy = sy - y0;
        int y1 = std::min(y0 + 1, h - 1);
        y0 = std::max(y0, 0);
        for (int x = 0; x < dst.w; ++x) {
            float sx = (x + 0.5f) * 0.5f - 0.5f;
            int x0 = (int)floorf(sx);
            float fx = sx - x0;
            int x1 = std::min(x0 + 1, w - 1);
            x0 = std::max(x0, 0);
            float a = src.d[(size_t)y0 * w + x0], b = src.d[(size_t)y0 * w + x1];
            float c = src.d[(size_t)y1 * w + x0], e = src.d[(size_t)y1 * w + x1];
            dst.d[(size_t)y * dst.w + x] = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy;
        }
    }
}

static void downsample2(const Img& src, Img& dst) {
    dst.create(src.w / 2, src.h / 2);
    for (int y = 0; y < dst.h; ++y)
        for (int x = 0; x < dst.w; ++x) {
            float s = src.d[(size_t)(2 * y) * src.w + 2 * x] + src.d[(size_t)(2 * y) * src.w + 2 * x + 1] +
                      src.d[(size_t)(2 * y + 1) * src.w + 2 * x] + src.d[(size_t)(2 * y + 1) * src.w + 2 * x + 1];
            dst.d[(size_t)y * dst.w + x] = 0.25f * s;
        }
}

struct RawKp {
    float x, y, sigma, resp;
    int octave, layer;
};

struct OriKp {
    float x, y, sigma, angle;
    int octave, layer;
};

// ---------------------------------------------------------------
Result sift_cpu(const unsigned char* bgr, int w0, int h0, const Params& p, Timings& t, bool use_omp) {
    double t0 = now_ms();
    g_omp = use_omp;
    Result res;
    // ---- gray
    Img gray;
    gray.create(w0, h0);
#pragma omp parallel for if (g_omp) schedule(static)
    for (int i = 0; i < w0 * h0; ++i)
        gray.d[i] = (0.114f * bgr[3 * i] + 0.587f * bgr[3 * i + 1] + 0.299f * bgr[3 * i + 2]) * (1.f / 255.f);
    t.gray = now_ms() - t0;

    t0 = now_ms();
    Img base;
    float sigma0 = p.sigma;
    if (p.upsample) {
        Img up;
        upsample2(gray, up);
        float sd = sqrtf(std::max(sigma0 * sigma0 - 4.f * 0.25f, 1e-4f));
        blur_sep(up, base, sd);
    } else {
        float sd = sqrtf(std::max(sigma0 * sigma0 - 0.25f, 1e-4f));
        blur_sep(gray, base, sd);
    }
    t.pyr = now_ms() - t0;

    int nOct = (int)(log2f((float)std::min(base.w, base.h)) - 2.f + 0.5f);
    if (nOct < 1) nOct = 1;
    if (nOct > 8) nOct = 8;
    const int L = p.layers;
    float k = powf(2.f, 1.f / L);

    std::vector<RawKp> raw;
    double tpyr = 0, tdog = 0, text = 0;
    double t1 = now_ms();

    std::vector<std::vector<Img>> gauss(nOct), dog(nOct);
    std::vector<int> gw(nOct), gh(nOct);

    Img prevLast;
    for (int o = 0; o < nOct; ++o) {
        double ta = now_ms();
        gauss[o].resize(L + 3);
        if (o == 0) {
            gauss[0][0] = base;
        } else {
            Img ds;
            downsample2(prevLast, ds);
            gauss[o][0] = ds;
        }
        float sig_prev = sigma0;
        for (int i = 1; i < L + 3; ++i) {
            float sig_total = sigma0 * powf(k, (float)i);
            float sig = sqrtf(std::max(sig_total * sig_total - sig_prev * sig_prev, 1e-8f));
            blur_sep(gauss[o][i - 1], gauss[o][i], sig);
            sig_prev = sig_total;
        }
        gw[o] = gauss[o][0].w;
        gh[o] = gauss[o][0].h;
        prevLast = gauss[o][L];
        tpyr += now_ms() - ta;

        ta = now_ms();
        dog[o].resize(L + 2);
        for (int i = 0; i < L + 2; ++i) {
            dog[o][i].create(gw[o], gh[o]);
            const float* a = gauss[o][i].d.data();
            const float* b = gauss[o][i + 1].d.data();
            float* c = dog[o][i].d.data();
            int n = gw[o] * gh[o];
            for (int j = 0; j < n; ++j) c[j] = b[j] - a[j];
        }
        tdog += now_ms() - ta;
    }
    t.pyr += tpyr;
    t.dog = tdog;

    if (const char* dp = getenv("SIFT_DUMP_GAUSS")) {
        FILE* f = fopen(dp, "wb");
        int hd[3] = {gw[0], gh[0], L + 3};
        fwrite(hd, 4, 3, f);
        for (int i = 0; i < L + 3; ++i) fwrite(gauss[0][i].d.data(), 4, (size_t)gw[0] * gh[0], f);
        fclose(f);
    }
    if (const char* dp = getenv("SIFT_DUMP_DOG")) {
        FILE* f = fopen(dp, "wb");
        int hd[2] = {gw[0], gh[0]};
        fwrite(hd, 4, 2, f);
        fwrite(dog[0][1].d.data(), 4, (size_t)gw[0] * gh[0], f);
        fclose(f);
    }
    // ---- extrema
    double te = now_ms();
    float thr = p.contrast / L;
    for (int o = 0; o < nOct; ++o) {
        const int w = gw[o], h = gh[o];
        for (int l = 1; l <= L; ++l) {
            const float* d0 = dog[o][l - 1].d.data();
            const float* d1 = dog[o][l].d.data();
            const float* d2 = dog[o][l + 1].d.data();
            std::vector<RawKp> local;
#pragma omp parallel if (g_omp && use_omp)
            {
                std::vector<RawKp> priv;
#pragma omp for schedule(static)
                for (int y = 1; y < h - 1; ++y) {
                    for (int x = 1; x < w - 1; ++x) {
                        float v[3][3][3];
                        for (int a = 0; a < 3; ++a)
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j) {
                                    const float* pl = (a == 0 ? d0 : (a == 1 ? d1 : d2));
                                    v[a][i][j] = pl[(size_t)(y + i - 1) * w + (x + j - 1)];
                                }
                        float val = v[1][1][1];
                        if (fabsf(val) <= thr) continue;
                        bool ismax = true, ismin = true;
                        for (int a = 0; a < 3; ++a)
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j) {
                                    if (a == 1 && i == 1 && j == 1) continue;
                                    if (v[a][i][j] >= val) ismax = false;
                                    if (v[a][i][j] <= val) ismin = false;
                                }
                        if (!ismax && !ismin) continue;

                        float xi = (float)x, yi = (float)y, off[3] = {0, 0, 0};
                        float H00 = 0, H11 = 0, H22 = 0, H01 = 0, H02 = 0, H12 = 0, contr = val;
                        bool bad = false;
                        for (int it = 0; it < 5; ++it) {
                            int cx = (int)(xi + 0.5f), cy = (int)(yi + 0.5f);
                            if (cx < 1 || cy < 1 || cx >= w - 1 || cy >= h - 1) { bad = true; break; }
                            float q[3][3][3];
                            for (int a = 0; a < 3; ++a)
                                for (int i = 0; i < 3; ++i)
                                    for (int j = 0; j < 3; ++j) {
                                        const float* pl = (a == 0 ? d0 : (a == 1 ? d1 : d2));
                                        q[a][i][j] = pl[(size_t)(cy + i - 1) * w + (cx + j - 1)];
                                    }
                            float g0 = 0.5f * (q[1][1][2] - q[1][1][0]);
                            float g1 = 0.5f * (q[1][2][1] - q[1][0][1]);
                            float g2 = 0.5f * (q[2][1][1] - q[0][1][1]);
                            H00 = q[1][1][2] + q[1][1][0] - 2.f * q[1][1][1];
                            H11 = q[1][2][1] + q[1][0][1] - 2.f * q[1][1][1];
                            H22 = q[2][1][1] + q[0][1][1] - 2.f * q[1][1][1];
                            H01 = 0.25f * (q[1][2][2] - q[1][2][0] - q[1][0][2] + q[1][0][0]);
                            H02 = 0.25f * (q[2][1][2] - q[2][1][0] - q[0][1][2] + q[0][1][0]);
                            H12 = 0.25f * (q[2][2][1] - q[2][0][1] - q[0][2][1] + q[0][0][1]);
                            float A = H00 * H11 - H01 * H01;
                            float B = H00 * H22 - H02 * H02;
                            float C = H11 * H22 - H12 * H12;
                            float D = -H00 * H12 + H01 * H02;
                            float E = -H11 * H02 + H01 * H12;
                            float F = -H22 * H01 + H02 * H12;
                            float det = H00 * C + H01 * F + H02 * E;
                            if (fabsf(det) < 1e-12f) { bad = true; break; }
                            float inv = 1.f / det;
                            off[0] = -inv * (C * g0 + F * g1 + E * g2);
                            off[1] = -inv * (F * g0 + B * g1 + D * g2);
                            off[2] = -inv * (E * g0 + D * g1 + A * g2);
                            contr = q[1][1][1] + 0.5f * (g0 * off[0] + g1 * off[1] + g2 * off[2]);
                            if (fabsf(off[0]) < 0.6f && fabsf(off[1]) < 0.6f && fabsf(off[2]) < 0.6f) break;
                            xi += off[0];
                            yi += off[1];
                        }
                        if (bad) continue;
                        if (fabsf(off[0]) > 0.6f || fabsf(off[1]) > 0.6f || fabsf(off[2]) > 0.6f) continue;
                        if (fabsf(contr) < thr) continue;
                        float tr = H00 + H11, det2 = H00 * H11 - H01 * H01;
                        if (det2 <= 0.f) continue;
                        if (tr * tr / det2 >= (p.edge + 1) * (p.edge + 1) / p.edge) continue;
                        RawKp rk;
                        rk.x = xi + off[0];
                        rk.y = yi + off[1];
                        rk.sigma = p.sigma * powf(k, (float)l);
                        rk.resp = fabsf(contr);
                        rk.octave = o;
                        rk.layer = l;
                        priv.push_back(rk);
                    }
                }
#pragma omp critical
                local.insert(local.end(), priv.begin(), priv.end());
            }
            raw.insert(raw.end(), local.begin(), local.end());
        }
    }
    t.extrema = now_ms() - te;
    if (const char* dp = getenv("SIFT_DUMP_RAW")) {
        FILE* f = fopen(dp, "wb");
        int nr = (int)raw.size();
        fwrite(&nr, 4, 1, f);
        for (int i = 0; i < nr; ++i) {
            float v[6] = {raw[i].x, raw[i].y, raw[i].sigma, raw[i].resp, (float)raw[i].octave,
                          (float)raw[i].layer};
            fwrite(v, 4, 6, f);
        }
        fclose(f);
    }
    te = now_ms();

    if ((int)raw.size() > p.maxKp) raw.resize(p.maxKp);

    // ---- orientation
    std::vector<OriKp> ori;
    ori.reserve((size_t)raw.size() * 2);
    for (size_t idx = 0; idx < raw.size(); ++idx) {
        const RawKp& kp = raw[idx];
        const Img& img = gauss[kp.octave][kp.layer];
        const int w = gw[kp.octave], h = gh[kp.octave];
        int cx = (int)(kp.x + 0.5f), cy = (int)(kp.y + 0.5f);
        float sigma = kp.sigma;
        int r = (int)(4.5f * sigma + 0.5f);
        float s2 = 2.f * (1.5f * sigma) * (1.5f * sigma);
        float hist[36];
        memset(hist, 0, sizeof(hist));
        for (int dy = -r; dy <= r; ++dy) {
            int yy = cy + dy;
            if (yy < 1 || yy >= h - 1) continue;
            for (int dx = -r; dx <= r; ++dx) {
                int xx = cx + dx;
                if (xx < 1 || xx >= w - 1) continue;
                float gx = img.d[(size_t)yy * w + xx + 1] - img.d[(size_t)yy * w + xx - 1];
                float gy = img.d[(size_t)(yy + 1) * w + xx] - img.d[(size_t)(yy - 1) * w + xx];
                float m = sqrtf(gx * gx + gy * gy);
                if (m < 1e-7f) continue;
                float a = atan2f(gy, gx) * 180.f / 3.14159265358979f;
                if (a < 0) a += 360.f;
                float wgt = m * expf(-(float)(dx * dx + dy * dy) / s2);
                float b = a * 0.1f;
                int b0 = (int)b;
                float f = b - b0;
                hist[b0 % 36] += wgt * (1 - f);
                hist[(b0 + 1) % 36] += wgt * f;
            }
        }
        for (int it = 0; it < 3; ++it) {
            float tmp[36];
            for (int b = 0; b < 36; ++b)
                tmp[b] = 0.25f * hist[(b + 35) % 36] + 0.5f * hist[b] + 0.25f * hist[(b + 1) % 36];
            memcpy(hist, tmp, sizeof(hist));
        }
        float hmax = 0;
        for (int b = 0; b < 36; ++b) hmax = std::max(hmax, hist[b]);
        if (hmax <= 0) continue;
        for (int b = 0; b < 36; ++b) {
            float v = hist[b];
            if (v < 0.8f * hmax) continue;
            float l = hist[(b + 35) % 36], rr = hist[(b + 1) % 36];
            if (!(v > l && v >= rr)) continue;
            float denom = l - 2.f * v + rr;
            float d = (fabsf(denom) > 1e-12f) ? 0.5f * (l - rr) / denom : 0.f;
            d = std::max(-0.5f, std::min(0.5f, d));
            float ang = (b + d + 0.5f) * 10.f;
            if (ang < 0) ang += 360.f;
            if (ang >= 360.f) ang -= 360.f;
            OriKp ok;
            ok.x = kp.x; ok.y = kp.y; ok.sigma = sigma; ok.angle = ang;
            ok.octave = kp.octave; ok.layer = kp.layer;
            ori.push_back(ok);
        }
    }
    t.orient = now_ms() - te;
    te = now_ms();

    // ---- descriptors
    res.kps.resize(ori.size());
    res.desc.assign(ori.size() * 128, 0.f);
    for (size_t i = 0; i < ori.size(); ++i) {
        const OriKp& k = ori[i];
        const Img& img = gauss[k.octave][k.layer];
        const int w = gw[k.octave], h = gh[k.octave];
        float hist[128];
        memset(hist, 0, sizeof(hist));
        float sigma = k.sigma;
        float hist_width = 3.f * sigma;
        int r = (int)(hist_width * 1.41421356f * 2.5f + 0.5f);
        float cos_t = cosf(k.angle * 3.14159265358979f / 180.f);
        float sin_t = sinf(k.angle * 3.14159265358979f / 180.f);
        int cx = (int)(k.x + 0.5f), cy = (int)(k.y + 0.5f);
        float wden = 2.f * 2.f * 2.f;
        for (int dy = -r; dy <= r; ++dy) {
            int yy = cy + dy;
            if (yy < 1 || yy >= h - 1) continue;
            for (int dx = -r; dx <= r; ++dx) {
                int xx = cx + dx;
                if (xx < 1 || xx >= w - 1) continue;
                float c_rot = (dx * cos_t + dy * sin_t) / hist_width;
                float r_rot = (-dx * sin_t + dy * cos_t) / hist_width;
                if (fabsf(c_rot) > 2.5f || fabsf(r_rot) > 2.5f) continue;
                float gx = img.d[(size_t)yy * w + xx + 1] - img.d[(size_t)yy * w + xx - 1];
                float gy = img.d[(size_t)(yy + 1) * w + xx] - img.d[(size_t)(yy - 1) * w + xx];
                float mag = sqrtf(gx * gx + gy * gy);
                if (mag < 1e-7f) continue;
                float ang = atan2f(gy, gx) * 180.f / 3.14159265358979f - k.angle;
                if (ang < 0) ang += 360.f;
                if (ang >= 360.f) ang -= 360.f;
                float wgt = mag * expf(-(r_rot * r_rot + c_rot * c_rot) / wden);
                float obin = ang * 0.02222222f;
                float rbin = r_rot + 1.5f;
                float cbin = c_rot + 1.5f;
                int r0 = (int)floorf(rbin), c0 = (int)floorf(cbin), o0 = (int)obin;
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
            }
        }
        float* d = res.desc.data() + (size_t)i * 128;
        float nrm = 0;
        for (int q = 0; q < 128; ++q) nrm += hist[q] * hist[q];
        nrm = 1.f / (sqrtf(nrm) + 1e-7f);
        for (int q = 0; q < 128; ++q) {
            float v = hist[q] * nrm;
            d[q] = std::min(v, 0.2f);
        }
        nrm = 0;
        for (int q = 0; q < 128; ++q) nrm += d[q] * d[q];
        nrm = 1.f / (sqrtf(nrm) + 1e-7f);
        for (int q = 0; q < 128; ++q) d[q] *= nrm;

        Kp& out = res.kps[i];
        float sc = (float)(1 << k.octave);
        out.x = k.x * sc;
        out.y = k.y * sc;
        out.sigma = k.sigma * sc;
        out.angle = k.angle;
        out.resp = 0;
        out.octave = k.octave;
        if (p.upsample) {
            out.x *= 0.5f;
            out.y *= 0.5f;
            out.sigma *= 0.5f;
        }
    }
    t.desc = now_ms() - te;
    t.raw = (int)raw.size();
    t.total = t.gray + t.pyr + t.dog + t.extrema + t.orient + t.desc;
    (void)t1;
    return res;
}

int sift_cpu_count(const unsigned char* bgr, int w, int h, const Params& p) {
    Timings t;
    Result r = sift_cpu(bgr, w, h, p, t, true);
    return (int)r.kps.size();
}

void write_keypoints(const std::string& path, const Result& r) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    int n = (int)r.kps.size();
    fwrite(&n, 4, 1, f);
    for (int i = 0; i < n; ++i) {
        float v[6] = {r.kps[i].x, r.kps[i].y, r.kps[i].sigma, r.kps[i].angle, r.kps[i].resp,
                      (float)r.kps[i].octave};
        fwrite(v, 4, 6, f);
    }
    if (!r.desc.empty()) fwrite(r.desc.data(), 4, (size_t)n * 128, f);
    fclose(f);
}