// TSVC ts018_s124 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts018_s124_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float c = v[2];
    const float d = v[3];
    const float e = v[4];
    a = (b > 0.0f ? b : c) + d * e;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts018_s124_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts018_s124", argc, argv);
}
