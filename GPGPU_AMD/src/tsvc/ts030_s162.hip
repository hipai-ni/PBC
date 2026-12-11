// TSVC ts030_s162 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The public case uses k=1.
#include "tsvc_benchmark.cuh"

extern "C" float ts030_s162_fp32(float *a, float *b, float *c, int k, int n);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    const float b = v[1];
    const float c = v[2];
    if (i + 1 < n) a = a0[i + 1] + b * c;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts030_s162_fp32(data.f[0], data.f[1], data.f[2], 1, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts030_s162", argc, argv);
}
