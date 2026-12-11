// TSVC ts040_s221 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Per-instance sequential prefix update of b.
#include "tsvc_benchmark.cuh"

extern "C" float ts040_s221_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    float* b = data.f[1];
    const float* c = data.f[2];
    const float* d = data.f[3];
        for (int i = 1; i < n; i++) {
            a[i] += c[i] * d[i];
            b[i] = b[i - 1] + a[i] + d[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts040_s221_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts040_s221", argc, argv);
}
