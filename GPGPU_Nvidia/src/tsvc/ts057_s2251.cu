// TSVC ts057_s2251 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts057_s2251_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    float& b = v[1];
    const float* c0 = in.f[2];
    const float d = v[3];
    const float e = v[4];
    const float prev = i == 0 ? 0.0f : b0[i - 1] + c0[i - 1];
    a = prev * e;
    b = a + d;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts057_s2251_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts057_s2251", argc, argv);
}
