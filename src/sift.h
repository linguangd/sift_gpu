#pragma once
#include <cstdint>
#include <vector>
#include <string>

struct Kp {
    float x, y;        // image coordinates (original resolution)
    float sigma;       // absolute scale
    float angle;       // degrees
    float resp;        // |DoG| response
    int octave;
};

struct Params {
    int layers = 3;
    float sigma = 1.6f;
    float contrast = 0.04f;
    float edge = 10.0f;
    bool upsample = true;
    int maxKp = 300000;
};

struct Timings {
    double gray = 0, pyr = 0, dog = 0, extrema = 0, orient = 0, desc = 0;
    double h2d = 0, d2h = 0, total = 0, alloc = 0, sync = 0;
    int raw = 0;
    double kernel_sum() const { return gray + pyr + dog + extrema + orient + desc; }
};

struct Result {
    std::vector<Kp> kps;
    std::vector<float> desc;  // 128 * kps.size()
};

// CPU reference (same arithmetic as the GPU version)
Result sift_cpu(const unsigned char* bgr, int w, int h, const Params& p, Timings& t, bool use_omp);

// Fault-injection: returns the detected keypoint count only (for parity checking)
int sift_cpu_count(const unsigned char* bgr, int w, int h, const Params& p);

void write_keypoints(const std::string& path, const Result& r);