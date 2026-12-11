// TSVC ts039_s1213 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts039_s1213_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    const float* b0 = in.f[1];
    float& b = v[1];
    const float c = v[2];
    const float* d0 = in.f[3];
    const float d = v[3];
    if (i > 0 && i + 1 < n) {
      const float previous = i == 1 ? b0[0] : a * d0[i - 1];
      a = previous + c;
      b = a0[i + 1] * d;
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts039_s1213_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts039_s1213", argc, argv);
}
