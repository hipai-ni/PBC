// TSVC ts054_s2244 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts054_s2244_fp32(float *a, float *b, float *c, float *e, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const float b = v[1];
    const float c = v[2];
    const float* e0 = in.f[3];
    a = i + 1 < n ? b + c : b0[i - 1] + e0[i - 1];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts054_s2244_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts054_s2244", argc, argv);
}
