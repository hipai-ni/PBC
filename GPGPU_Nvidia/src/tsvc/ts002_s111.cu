// TSVC ts002_s111 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Independent odd outputs read the preceding even input.
#include "tsvc_benchmark.cuh"

extern "C" float ts002_s111_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    const float b = v[1];
    if (i & 1) a = a0[i - 1] + b;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts002_s111_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts002_s111", argc, argv);
}
