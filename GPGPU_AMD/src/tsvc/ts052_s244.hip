// TSVC ts052_s244 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Earlier a writes are overwritten except at the final index.
#include "tsvc_benchmark.cuh"

extern "C" float ts052_s244_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    float& b = v[1];
    const float* c0 = in.f[2];
    const float c = v[2];
    const float* d0 = in.f[3];
    const float d = v[3];
    if (i + 1 < n) {
      a = b + c * d;
      b = c + b;
    } else {
      a = (c0[i - 1] + b0[i - 1]) + a * d0[i - 1];
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts052_s244_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts052_s244", argc, argv);
}
