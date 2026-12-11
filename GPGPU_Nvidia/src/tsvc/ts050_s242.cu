// TSVC ts050_s242 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Ordered scalar recurrence with the reference coefficients.
#include "tsvc_benchmark.cuh"

extern "C" float ts050_s242_fp32(float *a, float *b, float *c, float *d, float s1, float s2, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    const float* d = data.f[3];
    constexpr float s1 = 1.25f;
    constexpr float s2 = 0.75f;
        for (int i = 1; i < n; ++i) {
            a[i] = a[i - 1] + s1 + s2 + b[i] + c[i] + d[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts050_s242_fp32(data.f[0], data.f[1], data.f[2], data.f[3], 1.25f, 0.75f, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts050_s242", argc, argv);
}
