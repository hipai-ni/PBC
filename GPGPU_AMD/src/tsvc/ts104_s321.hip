// TSVC ts104_s321 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// First-order recurrence uses finite fractional coefficients.
#include "tsvc_benchmark.cuh"

extern "C" float ts104_s321_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
        for (int i = 1; i < n; i++) {
            a[i] += a[i-1] * b[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts104_s321_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts104_s321", argc, argv);
}
