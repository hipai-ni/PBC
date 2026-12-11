// TSVC ts130_s482 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Verifies both the update before early exit and the exit flag.
#include "tsvc_benchmark.cuh"

extern "C" float ts130_s482_fp32(float *a, float *b, float *c, int n, int *out_early_exit);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr bool status = true;
  static float initialize(int slot, int i, int n, int m, float value) {
    if (slot != 2) return value;
    const int stop = (i / n) % (n + 1);
    return i % n == stop ? 0.5f : -0.5f;
  }

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    int* out_early_exit = &status;
    if (out_early_exit) { *out_early_exit = 0; }

        for (int i = 0; i < n; i++) {
            a[i] += b[i] * c[i];
            if (c[i] > b[i]) { if (out_early_exit) { *out_early_exit = 1; } break; }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts130_s482_fp32(data.f[0], data.f[1], data.f[2], n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts130_s482", argc, argv);
}
