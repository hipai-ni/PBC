// TSVC ts129_s481 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The batch varies the exit position and includes no-exit instances.
#include "tsvc_benchmark.cuh"

extern "C" float ts129_s481_fp32(float *a, float *b, float *c, float *d, int n, int *out_early_exit);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr bool status = true;
  static float initialize(int slot, int i, int n, int m, float value) {
    if (slot != 3) return value;
    const int stop = (i / n) % (n + 1);
    return i % n == stop ? -0.25f : 0.25f;
  }

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    const float* d = data.f[3];
    int* out_early_exit = &status;
    if (out_early_exit) { *out_early_exit = 0; }

        for (int i = 0; i < n; i++) {
            if (d[i] < (float)0.) {
                { if (out_early_exit) { *out_early_exit = 1; } return 0.0f; }
            }
            a[i] += b[i] * c[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts129_s481_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts129_s481", argc, argv);
}
