// TSVC ts042_s222 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Repeated squaring with finite fractional inputs.
#include "tsvc_benchmark.cuh"

extern "C" float ts042_s222_fp32(float *a, float *b, float *c, float *e, int n);

namespace {

struct Kernel : tsvc::Config<4, 9, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    float* e = data.f[3];
        for (int i = 1; i < n; i++) {
            a[i] += b[i] * c[i];
            e[i] = e[i - 1] * e[i - 1];
            a[i] -= b[i] * c[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts042_s222_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts042_s222", argc, argv);
}
