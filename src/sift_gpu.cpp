#include "sift.h"
#include <nvrtc.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define MAXOCT 10
#define MAXLAY 8
#define MAXR 16

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

#define CK(x)                                                                      \
    do {                                                                           \
        CUresult e_ = (x);                                                         \
        if (e_ != CUDA_SUCCESS) {                                                  \
            const char* s_ = nullptr;                                              \
            cuGetErrorString(e_, &s_);                                             \
            printf("[CUDA ERROR] %s @ %s:%d\n", s_ ? s_ : "?", __FILE__, __LINE__); \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

struct GpuBuffer {
    CUdeviceptr p = 0;
    size_t n = 0;
    bool owned = true;
    GpuBuffer() = default;
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& o) noexcept : p(o.p), n(o.n), owned(o.owned) { o.p = 0; o.n = 0; }
    GpuBuffer& operator=(GpuBuffer&& o) noexcept {
        if (this != &o) {
            if (p && owned) cuMemFree(p);
            p = o.p; n = o.n; owned = o.owned;
            o.p = 0; o.n = 0;
        }
        return *this;
    }
    void alloc(size_t bytes) {
        if (p && owned && n >= bytes) return;
        if (p && owned) cuMemFree(p);
        CK(cuMemAlloc(&p, bytes));
        n = bytes;
        owned = true;
    }
    void alias(const GpuBuffer& o) {
        if (p && owned) cuMemFree(p);
        p = o.p;
        n = o.n;
        owned = false;
    }
    ~GpuBuffer() { if (p && owned) cuMemFree(p); }
};

struct PinnedBuf {
    void* p = nullptr;
    size_t n = 0;
    void alloc(size_t bytes) {
        if (p && n >= bytes) return;
        if (p) cuMemFreeHost(p);
        CK(cuMemAllocHost(&p, bytes));
        n = bytes;
    }
    ~PinnedBuf() { if (p) cuMemFreeHost(p); }
};

struct GpuSift {
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUfunction f_gray{}, f_up{}, f_down{}, f_gh{}, f_gv{}, f_gvdog{}, f_dog{};
    CUfunction f_ext{}, f_ori{}, f_ori_w{}, f_desc{}, f_desc_w{};
    bool fused_dog = false, warp_ori = true, warp_desc = true;
    int BW = 32, BH = 8;

    // plan
    int W = 0, H = 0, L = 0, nOct = 0, maxKp = 0;
    bool up = true;
    bool plan_ready = false;
    float kk = 1.f;
    std::vector<int> gw, gh;
    std::vector<float> sig;
    std::vector<int> coef_slot;  // slot index per (o,i)
    std::vector<int> coef_r;
    std::vector<GpuBuffer> gbuf, dbuf;

    GpuBuffer d_bgr, d_gray, d_tmp, d_base, d_coefs, d_gptr, d_raw, d_ori, d_desc, d_cnt, d_gw, d_gh;
    PinnedBuf pin_in, pin_kp, pin_desc;
    std::vector<CUevent> ev;

    void init(const char* kernels_src, const std::vector<std::string>& defs) {
        static bool ctx_done = false;
        if (!ctx_done) {
            CK(cuInit(0));
            CUdevice dev;
            CK(cuDeviceGet(&dev, 0));
            CUcontext c;
            CK(cuDevicePrimaryCtxRetain(&c, dev));
            CK(cuCtxSetCurrent(c));
            ctx = c;
            ctx_done = true;
        }
        nvrtcProgram prog;
        nvrtcCreateProgram(&prog, kernels_src, "sift_kernels.cu", 0, nullptr, nullptr);
        std::vector<const char*> opts = {"--gpu-architecture=compute_75", "--std=c++14",
                                         "-default-device"};
        for (auto& d : defs) opts.push_back(d.c_str());
        nvrtcResult r = nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
        size_t lsz = 0;
        nvrtcGetProgramLogSize(prog, &lsz);
        if (lsz > 1) {
            std::vector<char> log(lsz);
            nvrtcGetProgramLog(prog, log.data());
            if (r != NVRTC_SUCCESS) printf("[NVRTC] %s\n", log.data());
        }
        if (r != NVRTC_SUCCESS) {
            printf("NVRTC compile failed (%d)\n", (int)r);
            exit(1);
        }
        size_t psz = 0;
        nvrtcGetPTXSize(prog, &psz);
        std::vector<char> ptx(psz);
        nvrtcGetPTX(prog, ptx.data());
        nvrtcDestroyProgram(&prog);
        CK(cuModuleLoadDataEx(&mod, ptx.data(), 0, nullptr, nullptr));
        CK(cuModuleGetFunction(&f_gray, mod, "k_gray"));
        CK(cuModuleGetFunction(&f_up, mod, "k_upsample"));
        CK(cuModuleGetFunction(&f_down, mod, "k_down"));
        CK(cuModuleGetFunction(&f_gh, mod, "k_gauss_h"));
        CK(cuModuleGetFunction(&f_gv, mod, "k_gauss_v"));
        CK(cuModuleGetFunction(&f_gvdog, mod, "k_gauss_v_dog"));
        CK(cuModuleGetFunction(&f_dog, mod, "k_dog"));
        CK(cuModuleGetFunction(&f_ext, mod, "k_extrema"));
        CK(cuModuleGetFunction(&f_ori, mod, "k_orient"));
        CK(cuModuleGetFunction(&f_ori_w, mod, "k_orient_warp"));
        CK(cuModuleGetFunction(&f_desc, mod, "k_desc"));
        CK(cuModuleGetFunction(&f_desc_w, mod, "k_desc_warp"));
        for (auto& d : defs) {
            if (d == "-DFUSE_DOG") fused_dog = true;
            if (d == "-DNO_WARP") { warp_ori = false; warp_desc = false; }
            if (d == "-DNO_WARP_DESC") warp_desc = false;
            if (d == "-DNO_WARP_ORI") warp_ori = false;
            if (d.rfind("-DBLOCK_W=", 0) == 0) BW = atoi(d.c_str() + 10);
            if (d.rfind("-DBLOCK_H=", 0) == 0) BH = atoi(d.c_str() + 10);
        }
        ev.resize(20);
        for (auto& e : ev) cuEventCreate(&e, CU_EVENT_DEFAULT);
        if (getenv("SIFT_KERNEL_INFO")) {
            struct {const char* n; CUfunction f;} tb[] = {
                {"k_gray", f_gray}, {"k_upsample", f_up}, {"k_down", f_down},
                {"k_gauss_h", f_gh}, {"k_gauss_v", f_gv}, {"k_gauss_v_dog", f_gvdog},
                {"k_dog", f_dog}, {"k_extrema", f_ext}, {"k_orient", f_ori},
                {"k_orient_warp", f_ori_w}, {"k_desc", f_desc}, {"k_desc_warp", f_desc_w}};
            for (auto& t : tb) {
                int nr = 0, ssz = 0, mt = 0, mr = 0;
                cuFuncGetAttribute(&nr, CU_FUNC_ATTRIBUTE_NUM_REGS, t.f);
                cuFuncGetAttribute(&ssz, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, t.f);
                cuFuncGetAttribute(&mt, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, t.f);
                cuFuncGetAttribute(&mr, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, t.f);
                printf("[KERNEL] %-16s regs=%-3d smem=%-5d local=%-5d maxthreads=%d\n",
                       t.n, nr, ssz, mr, mt);
            }
        }
    }

    template <class... A>
    void go(CUfunction f, int gx, int gy, int bx, int by, A... args) {
        void* p[] = {(void*)&args...};
        CUresult r = cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, nullptr, p, nullptr);
        if (r != CUDA_SUCCESS) printf("[launch] err %d\n", (int)r);
    }

    int add_coef(std::vector<float>& pack, float sigma) {
        int r = (int)(4.f * sigma + 0.5f);
        r = std::max(1, std::min(r, MAXR));
        std::vector<float> c(2 * r + 1);
        float s = 0;
        for (int i = -r; i <= r; ++i) {
            c[i + r] = expf(-(float)(i * i) / (2 * sigma * sigma));
            s += c[i + r];
        }
        for (auto& v : c) v /= s;
        int slot = (int)coef_r.size();
        coef_r.push_back(r);
        for (int i = 0; i < 33; ++i) pack.push_back(i <= 2 * r ? c[i] : 0.f);
        return slot;
    }

    void build_plan(int w_, int h_, const Params& p) {
        W = w_;
        H = h_;
        L = p.layers;
        up = p.upsample;
        maxKp = p.maxKp;
        kk = powf(2.f, 1.f / L);
        int bw = up ? W * 2 : W, bh = up ? H * 2 : H;
        nOct = (int)(log2f((float)std::min(bw, bh)) - 2.f + 0.5f);
        nOct = std::max(1, std::min(nOct, MAXOCT - 1));

        gw.assign(nOct, 0);
        gh.assign(nOct, 0);
        sig.assign((size_t)nOct * (L + 3), 0.f);
        coef_slot.assign((size_t)nOct * (L + 3) + 1, 0);
        coef_r.clear();
        std::vector<float> pack;

        d_bgr.alloc((size_t)W * H * 3);
        d_gray.alloc((size_t)W * H * 4);
        pin_in.alloc((size_t)W * H * 3);
        d_tmp.alloc((size_t)bw * bh * 4);
        d_base.alloc((size_t)bw * bh * 4);
        d_raw.alloc((size_t)maxKp * 24);
        d_ori.alloc((size_t)maxKp * 2 * 28);
        d_cnt.alloc(4);

        // pre-blur coefficient (slot 0)
        float sd0 = up ? sqrtf(std::max(p.sigma * p.sigma - 1.0f, 1e-4f))
                       : sqrtf(std::max(p.sigma * p.sigma - 0.25f, 1e-4f));
        add_coef(pack, sd0);

        gbuf.clear();
        gbuf.resize((size_t)nOct * (L + 3));
        dbuf.clear();
        dbuf.resize((size_t)nOct * (L + 2));

        int ow = bw, oh = bh;
        gw[0] = ow;
        gh[0] = oh;
        sig[0] = p.sigma;
        for (int o = 0; o < nOct; ++o) {
            if (o > 0) {
                int pw = gw[o - 1], ph = gh[o - 1];
                ow = pw / 2;
                oh = ph / 2;
                gbuf[(size_t)o * (L + 3)].alloc((size_t)ow * oh * 4);
                gw[o] = ow;
                gh[o] = oh;
                sig[(size_t)o * (L + 3)] = p.sigma;
            }
            float sig_prev = sig[(size_t)o * (L + 3)];
            for (int i = 1; i < L + 3; ++i) {
                float sig_total = p.sigma * powf(kk, (float)i);
                float sd = sqrtf(std::max(sig_total * sig_total - sig_prev * sig_prev, 1e-8f));
                gbuf[(size_t)o * (L + 3) + i].alloc((size_t)gw[o] * gh[o] * 4);
                dbuf[(size_t)o * (L + 2) + std::min(i - 1, L + 1)].alloc((size_t)gw[o] * gh[o] * 4);
                sig[(size_t)o * (L + 3) + i] = sig_total;
                coef_slot[(size_t)o * (L + 3) + i] = add_coef(pack, sd);
                sig_prev = sig_total;
            }
        }
        // upload coefficient table once
        d_coefs.alloc(sizeof(float) * pack.size());
        CK(cuMemcpyHtoD(d_coefs.p, pack.data(), sizeof(float) * pack.size()));

        // pointer table for multi-octave kernels
        std::vector<CUdeviceptr> gptrs((size_t)MAXOCT * MAXLAY, 0);
        for (int o = 0; o < nOct; ++o)
            for (int i = 0; i < L + 3 && i < MAXLAY; ++i) gptrs[(size_t)o * MAXLAY + i] = gbuf[(size_t)o * (L + 3) + i].p;
        d_gptr.alloc(sizeof(CUdeviceptr) * gptrs.size());
        CK(cuMemcpyHtoD(d_gptr.p, gptrs.data(), sizeof(CUdeviceptr) * gptrs.size()));
        std::vector<int> gwi(MAXOCT, 0), ghi(MAXOCT, 0);
        for (int o = 0; o < nOct; ++o) {
            gwi[o] = gw[o];
            ghi[o] = gh[o];
        }
        d_gw.alloc(sizeof(int) * MAXOCT);
        d_gh.alloc(sizeof(int) * MAXOCT);
        CK(cuMemcpyHtoD(d_gw.p, gwi.data(), sizeof(int) * MAXOCT));
        CK(cuMemcpyHtoD(d_gh.p, ghi.data(), sizeof(int) * MAXOCT));
        if (getenv("SIFT_KERNEL_INFO")) {
            size_t pyr = 0;
            for (auto& g : gbuf) pyr += g.n;
            for (auto& g : dbuf) pyr += g.n;
            printf("[MEM] input %dx%d, octaves=%d, pyramid=%.1f MB, buffers=%.1f MB, total=%.1f MB\n",
                   W, H, nOct, pyr / 1048576.0,
                   (d_bgr.n + d_gray.n + d_tmp.n + d_base.n + d_raw.n + d_ori.n) / 1048576.0,
                   (pyr + d_bgr.n + d_gray.n + d_tmp.n + d_base.n + d_raw.n + d_ori.n) / 1048576.0);
            printf("[MEM] gaussian layers per octave=%d, dog layers per octave=%d\n", L + 3, L + 2);
        }
        plan_ready = true;
    }

    Result run(const unsigned char* bgr, int w_, int h_, const Params& p, Timings& t) {
        Result res;
        if (!plan_ready || w_ != W || h_ != H || p.layers != L || p.upsample != up ||
            p.maxKp != maxKp) {
            double ta = now_ms();
            build_plan(w_, h_, p);
            t.alloc = now_ms() - ta;
        }
        const int bw = up ? W * 2 : W, bh = up ? H * 2 : H;
        memcpy(pin_in.p, bgr, (size_t)W * H * 3);

        int m = 0;
        cuEventRecord(ev[m++], 0);
        CK(cuMemcpyHtoDAsync(d_bgr.p, pin_in.p, (size_t)W * H * 3, 0));
        cuEventRecord(ev[m++], 0);
        go(f_gray, (W + BW - 1) / BW, (H + BH - 1) / BH, BW, BH, d_bgr.p, d_gray.p, W, H);
        cuEventRecord(ev[m++], 0);

        // base of octave 0
        const CUdeviceptr coef0 = d_coefs.p;
        if (up) {
            go(f_up, (bw + BW - 1) / BW, (bh + BH - 1) / BH, BW, BH, d_gray.p, d_base.p, W, H, bw, bh);
            go(f_gh, (bw + BW - 1) / BW, (bh + BH - 1) / BH, BW, BH, d_base.p, d_tmp.p, bw, bh,
               coef_r[0], coef0);
            go(f_gv, (bw + BW - 1) / BW, (bh + BH - 1) / BH, BW, BH, d_tmp.p, d_base.p, bw, bh,
               coef_r[0], coef0);
        } else {
            go(f_gh, (bw + BW - 1) / BW, (bh + BH - 1) / BH, BW, BH, d_gray.p, d_tmp.p, bw, bh,
               coef_r[0], coef0);
            go(f_gv, (bw + BW - 1) / BW, (bh + BH - 1) / BH, BW, BH, d_tmp.p, d_base.p, bw, bh,
               coef_r[0], coef0);
        }
        cuEventRecord(ev[m++], 0);

        gbuf[0].alias(d_base);
        for (int o = 0; o < nOct; ++o) {
            if (o > 0) {
                int pw = gw[o - 1], ph = gh[o - 1];
                go(f_down, (gw[o] + BW - 1) / BW, (gh[o] + BH - 1) / BH, BW, BH,
                   gbuf[(size_t)(o - 1) * (L + 3) + L].p, gbuf[(size_t)o * (L + 3)].p, pw, ph, gw[o],
                   gh[o]);
            }
            for (int i = 1; i < L + 3; ++i) {
                int sl = coef_slot[(size_t)o * (L + 3) + i];
                CUdeviceptr cp = d_coefs.p + (size_t)sl * 33 * 4;
                int r = coef_r[sl];
                CUdeviceptr srcp = gbuf[(size_t)o * (L + 3) + i - 1].p;
                CUdeviceptr dstp = gbuf[(size_t)o * (L + 3) + i].p;
                go(f_gh, (gw[o] + BW - 1) / BW, (gh[o] + BH - 1) / BH, BW, BH, srcp, d_tmp.p, gw[o],
                   gh[o], r, cp);
                if (fused_dog)
                    go(f_gvdog, (gw[o] + BW - 1) / BW, (gh[o] + BH - 1) / BH, BW, BH, d_tmp.p, dstp,
                       srcp, dbuf[(size_t)o * (L + 2) + i - 1].p, gw[o], gh[o], r, cp);
                else
                    go(f_gv, (gw[o] + BW - 1) / BW, (gh[o] + BH - 1) / BH, BW, BH, d_tmp.p, dstp,
                       gw[o], gh[o], r, cp);
            }
        }
        cuEventRecord(ev[m++], 0);

        if (!fused_dog) {
            for (int o = 0; o < nOct; ++o)
                for (int i = 0; i < L + 2; ++i) {
                    int n = gw[o] * gh[o];
                    go(f_dog, (n + 255) / 256, 1, 256, 1, gbuf[(size_t)o * (L + 3) + i].p,
                       gbuf[(size_t)o * (L + 3) + i + 1].p, dbuf[(size_t)o * (L + 2) + i].p, n);
                }
        }
        cuEventRecord(ev[m++], 0);

        if (const char* dp = getenv("SIFT_DUMP_GAUSS")) {
            FILE* f = fopen(dp, "wb");
            int hd[3] = {gw[0], gh[0], L + 3};
            fwrite(hd, 4, 3, f);
            std::vector<float> tmp((size_t)gw[0] * gh[0]);
            for (int i = 0; i < L + 3; ++i) {
                CK(cuMemcpyDtoH(tmp.data(), gbuf[i].p, (size_t)gw[0] * gh[0] * 4));
                fwrite(tmp.data(), 4, tmp.size(), f);
            }
            fclose(f);
        }
        if (const char* dp = getenv("SIFT_DUMP_DOG")) {
            FILE* f = fopen(dp, "wb");
            int hd[2] = {gw[0], gh[0]};
            fwrite(hd, 4, 2, f);
            std::vector<float> tmp((size_t)gw[0] * gh[0]);
            CK(cuMemcpyDtoH(tmp.data(), dbuf[1].p, (size_t)gw[0] * gh[0] * 4));
            fwrite(tmp.data(), 4, tmp.size(), f);
            fclose(f);
        }
        int zero = 0;
        CK(cuMemcpyHtoD(d_cnt.p, &zero, 4));
        for (int o = 0; o < nOct; ++o)
            for (int l = 1; l <= L; ++l)
                go(f_ext, (gw[o] + BW - 1) / BW, (gh[o] + BH - 1) / BH, BW, BH,
                   dbuf[(size_t)o * (L + 2) + l - 1].p, dbuf[(size_t)o * (L + 2) + l].p,
                   dbuf[(size_t)o * (L + 2) + l + 1].p, gw[o], gh[o], p.contrast / L, p.edge, l,
                   sig[(size_t)o * (L + 3) + l], o, d_raw.p, d_cnt.p, maxKp);
        cuEventRecord(ev[m++], 0);
        int nraw = 0;
        CK(cuMemcpyDtoH(&nraw, d_cnt.p, 4));
        if (const char* dp = getenv("SIFT_DUMP_RAW")) {
            FILE* f = fopen(dp, "wb");
            fwrite(&nraw, 4, 1, f);
            std::vector<float> tmp((size_t)std::max(nraw, 1) * 6);
            CK(cuMemcpyDtoH(tmp.data(), d_raw.p, (size_t)nraw * 24));
            fwrite(tmp.data(), 4, (size_t)nraw * 6, f);
            fclose(f);
        }
        cuEventRecord(ev[m++], 0);
        if (getenv("SIFT_DEBUG")) {
            std::vector<float> tmp((size_t)std::max(nraw, 1) * 6);
            CK(cuMemcpyDtoH(tmp.data(), d_raw.p, (size_t)nraw * 24));
            for (int i = 0; i < 3 && i < nraw; ++i)
                printf("[raw %d] x=%.3f y=%.3f s=%.4f resp=%.5f oct=%d layer=%d\n", i, tmp[i * 6],
                       tmp[i * 6 + 1], tmp[i * 6 + 2], tmp[i * 6 + 3],
                       ((const int*)tmp.data())[i * 6 + 4], ((const int*)tmp.data())[i * 6 + 5]);
            const int* it = (const int*)tmp.data();
            for (int o = 0; o < nOct; ++o) {
                int c = 0;
                for (int i = 0; i < nraw; ++i)
                    if (it[i * 6 + 4] == o) c++;
                printf("[oct %d] pre_orientation_keypoints=%d size=%dx%d\n", o, c, gw[o], gh[o]);
            }
        }

        CK(cuMemcpyHtoD(d_cnt.p, &zero, 4));
        if (warp_ori)
            go(f_ori_w, (nraw * 32 + 255) / 256, 1, 256, 1, d_raw.p, nraw, d_gptr.p, d_gw.p, d_gh.p,
               d_ori.p, d_cnt.p, maxKp);
        else
            go(f_ori, (nraw + 127) / 128, 1, 128, 1, d_raw.p, nraw, d_gptr.p, d_gw.p, d_gh.p, d_ori.p,
               d_cnt.p, maxKp);
        cuEventRecord(ev[m++], 0);
        int nori = 0;
        CK(cuMemcpyDtoH(&nori, d_cnt.p, 4));
        if (nori > maxKp) nori = maxKp;
        cuEventRecord(ev[m++], 0);

        d_desc.alloc((size_t)std::max(nori, 1) * 128 * 4);
        if (warp_desc)
            go(f_desc_w, (nori * 32 + 255) / 256, 1, 256, 1, d_ori.p, nori, d_gptr.p, d_gw.p, d_gh.p,
               d_desc.p);
        else
            go(f_desc, (nori + 127) / 128, 1, 128, 1, d_ori.p, nori, d_gptr.p, d_gw.p, d_gh.p, d_desc.p);
        cuEventRecord(ev[m++], 0);

        pin_kp.alloc((size_t)std::max(nori, 1) * 28);
        pin_desc.alloc((size_t)std::max(nori, 1) * 512);
        CK(cuMemcpyDtoHAsync(pin_kp.p, d_ori.p, (size_t)nori * 28, 0));
        cuEventRecord(ev[m++], 0);
        CK(cuMemcpyDtoHAsync(pin_desc.p, d_desc.p, (size_t)nori * 128 * 4, 0));
        cuEventRecord(ev[m++], 0);
        CK(cuCtxSynchronize());

        auto el = [&](int a, int b) {
            float ms = 0;
            cuEventElapsedTime(&ms, ev[a], ev[b]);
            return (double)ms;
        };
        t.h2d = el(0, 1);
        t.gray = el(1, 2);
        t.pyr = el(2, 4);
        t.dog = el(4, 5);
        t.extrema = el(5, 6);
        t.sync = el(6, 7) + el(8, 9);
        t.orient = el(7, 8);
        t.desc = el(9, 10);
        t.d2h = el(10, 12);
        t.total = el(0, 12);
        t.raw = nraw;

        res.kps.resize(nori);
        res.desc.assign((size_t)nori * 128, 0.f);
        const float* hkp = (const float*)pin_kp.p;
        const int* hki = (const int*)pin_kp.p;
        if (nori) memcpy(res.desc.data(), pin_desc.p, (size_t)nori * 128 * 4);
        for (int i = 0; i < nori; ++i) {
            float x = hkp[i * 7 + 0], y = hkp[i * 7 + 1], s = hkp[i * 7 + 2], a = hkp[i * 7 + 3];
            int oct = hki[i * 7 + 4];
            float sc = (float)(1 << oct);
            Kp& kp = res.kps[i];
            kp.x = x * sc;
            kp.y = y * sc;
            kp.sigma = s * sc;
            kp.angle = a;
            kp.resp = 0;
            kp.octave = oct;
            if (up) {
                kp.x *= 0.5f;
                kp.y *= 0.5f;
                kp.sigma *= 0.5f;
            }
        }
        std::vector<int> idx(nori);
        for (int i = 0; i < nori; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (res.kps[a].octave != res.kps[b].octave) return res.kps[a].octave < res.kps[b].octave;
            if (res.kps[a].y != res.kps[b].y) return res.kps[a].y < res.kps[b].y;
            return res.kps[a].x < res.kps[b].x;
        });
        Result sorted;
        sorted.kps.resize(nori);
        sorted.desc.resize((size_t)nori * 128);
        for (int i = 0; i < nori; ++i) {
            sorted.kps[i] = res.kps[idx[i]];
            memcpy(&sorted.desc[(size_t)i * 128], &res.desc[(size_t)idx[i] * 128], 128 * 4);
        }
        return sorted;
    }
};

static std::string load_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void* gpu_create(const char* kernel_path, const std::vector<std::string>& defs) {
    std::string src = load_file(kernel_path);
    if (src.empty()) {
        printf("cannot open kernel file %s\n", kernel_path);
        exit(1);
    }
    GpuSift* g = new GpuSift();
    g->init(src.c_str(), defs);
    return g;
}

Result gpu_run(void* handle, const unsigned char* bgr, int w, int h, const Params& p, Timings& t) {
    return ((GpuSift*)handle)->run(bgr, w, h, p, t);
}

void gpu_destroy(void* handle) { delete (GpuSift*)handle; }