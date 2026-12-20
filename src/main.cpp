#include "sift.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define NOMINMAX
#include <windows.h>
#include <gdiplus.h>

void* gpu_create(const char* kernel_path, const std::vector<std::string>& defs);
Result gpu_run(void* handle, const unsigned char* bgr, int w, int h, const Params& p, Timings& t);
void gpu_destroy(void* h);

static bool has_png_ext(const std::string& path) {
    if (path.size() < 4) return false;
    std::string ext = path.substr(path.size() - 4);
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext == ".png";
}

static bool load_png_bgr(const std::string& path, std::vector<unsigned char>& buf, int& w, int& h) {
    int n = MultiByteToWideChar(CP_ACP, 0, path.c_str(), -1, nullptr, 0);
    if (n <= 0) return false;
    std::wstring wpath((size_t)n, L'\0');
    MultiByteToWideChar(CP_ACP, 0, path.c_str(), -1, &wpath[0], n);

    Gdiplus::GdiplusStartupInput input;
    ULONG_PTR token = 0;
    if (Gdiplus::GdiplusStartup(&token, &input, nullptr) != Gdiplus::Ok) return false;

    bool ok = false;
    {
        Gdiplus::Bitmap bmp(wpath.c_str());
        if (bmp.GetLastStatus() == Gdiplus::Ok && bmp.GetWidth() > 0 && bmp.GetHeight() > 0) {
            w = (int)bmp.GetWidth();
            h = (int)bmp.GetHeight();
            Gdiplus::Rect rect(0, 0, w, h);
            Gdiplus::BitmapData bd;
            if (bmp.LockBits(&rect, Gdiplus::ImageLockModeRead,
                             PixelFormat24bppRGB, &bd) == Gdiplus::Ok) {
                if (bd.Scan0 && bd.Stride >= w * 3) {
                    buf.resize((size_t)w * h * 3);
                    const unsigned char* base = static_cast<const unsigned char*>(bd.Scan0);
                    for (int y = 0; y < h; ++y) {
                        memcpy(&buf[(size_t)y * w * 3], base + (size_t)y * bd.Stride,
                               (size_t)w * 3);
                    }
                    ok = true;
                }
                bmp.UnlockBits(&bd);
            }
        }
    }
    Gdiplus::GdiplusShutdown(token);
    return ok;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    std::string img, mode = "gpu", kernel = "src/sift_kernels.cu", out, defs_str;
    int w = 0, h = 0, iters = 20, warmup = 3;
    Params p;
    bool dump = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--img") img = nxt();
        else if (a == "--mode") mode = nxt();
        else if (a == "--kernel") kernel = nxt();
        else if (a == "--iters") iters = atoi(nxt().c_str());
        else if (a == "--warmup") warmup = atoi(nxt().c_str());
        else if (a == "--out") out = nxt();
        else if (a == "--defs") defs_str = nxt();
        else if (a == "--layers") p.layers = atoi(nxt().c_str());
        else if (a == "--contrast") p.contrast = (float)atof(nxt().c_str());
        else if (a == "--no-upsample") p.upsample = false;
        else if (a == "--dump") dump = true;
    }
    if (img.empty()) {
        printf("usage: --img x.png|x.bgr [--mode gpu|cpu|cpu_omp] ...\n");
        return 1;
    }
    if (mode != "gpu" && mode != "cpu" && mode != "cpu_omp") {
        fprintf(stderr,
                "[ERROR] unknown --mode \"%s\". valid: gpu | cpu | cpu_omp\n"
                "        OpenCV baseline is measured by bench_sweep.py via python cv2.\n",
                mode.c_str());
        return 2;
    }
    std::vector<unsigned char> buf;
    if (has_png_ext(img)) {
        if (!load_png_bgr(img, buf, w, h)) {
            fprintf(stderr, "[ERROR] failed to read PNG %s\n", img.c_str());
            return 1;
        }
    } else {
        FILE* f = fopen(img.c_str(), "rb");
        if (!f) { printf("no such file %s\n", img.c_str()); return 1; }
        int hdr[2];
        if (fread(hdr, 4, 2, f) != 2) { fclose(f); return 1; }
        w = hdr[0]; h = hdr[1];
        buf.resize((size_t)w * h * 3);
        if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return 1; }
        fclose(f);
    }

    std::vector<std::string> defs;
    if (!defs_str.empty()) {
        size_t s = 0;
        while (s < defs_str.size()) {
            size_t e = defs_str.find(';', s);
            if (e == std::string::npos) e = defs_str.size();
            defs.push_back(defs_str.substr(s, e - s));
            s = e + 1;
        }
    }

    void* gh = nullptr;
    if (mode == "gpu") gh = gpu_create(kernel.c_str(), defs);

    Result r;
    Timings t;
    int raw_cnt = 0;
    std::vector<double> st_sync; std::vector<double> tot, st_gray, st_pyr, st_dog, st_ext, st_ori, st_desc, st_h2d, st_d2h;
    for (int it = 0; it < warmup + iters; ++it) {
        t = Timings();
        if (mode == "gpu") r = gpu_run(gh, buf.data(), w, h, p, t);
        else r = sift_cpu(buf.data(), w, h, p, t, mode == "cpu_omp");
        raw_cnt = t.raw;
        if (it >= warmup) {
            tot.push_back(t.total);
            st_gray.push_back(t.gray);
            st_pyr.push_back(t.pyr);
            st_dog.push_back(t.dog);
            st_ext.push_back(t.extrema);
            st_ori.push_back(t.orient);
            st_desc.push_back(t.desc);
            st_h2d.push_back(t.h2d);
            st_d2h.push_back(t.d2h); st_sync.push_back(t.sync);
        }
    }
    if (gh) gpu_destroy(gh);

    std::string defs_json = defs_str.empty() ? "" : defs_str;
    for (auto& c : defs_json) if (c == ';') c = ',';
    printf("{\"mode\":\"%s\",\"w\":%d,\"h\":%d,\"layers\":%d,\"upsample\":%d,\"defs\":\"%s\","
           "\"count\":%d,\"iters\":%d,\"total\":%.4f,\"gray\":%.4f,\"pyr\":%.4f,\"dog\":%.4f,"
           "\"extrema\":%.4f,\"orient\":%.4f,\"desc\":%.4f,\"h2d\":%.4f,\"d2h\":%.4f,"
           "\"pre_orientation_keypoints\":%d,\"sync\":%.4f}\n",
           mode.c_str(), w, h, p.layers, (int)p.upsample, defs_json.c_str(), (int)r.kps.size(), iters,
           median(tot), median(st_gray), median(st_pyr), median(st_dog), median(st_ext),
           median(st_ori), median(st_desc), median(st_h2d), median(st_d2h), raw_cnt, median(st_sync));

    if (dump && !out.empty()) write_keypoints(out, r);
    return 0;
}