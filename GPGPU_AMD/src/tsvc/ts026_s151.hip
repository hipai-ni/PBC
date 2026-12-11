// TSVC ts026_s151 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Inlines the reference helper over the immutable neighbor input.
#include "tsvc_benchmark.cuh"

extern "C" float ts026_s151_fp32(float *a, float *b, int n);

namespace {

__device__ __forceinline__ float s151s(const float* a, const float* b, int i, int offset) {
  return a[i + offset] + b[i];
}

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    const float* b0 = in.f[1];
    if (i + 1 < n) a = s151s(a0, b0, i, 1);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts026_s151_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts026_s151", argc, argv);
}
