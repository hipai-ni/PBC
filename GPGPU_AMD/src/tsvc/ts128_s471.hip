// TSVC ts128_s471 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts128_s471_fp32(float *b, float *c, float *d, float *e, float *x, int n);

namespace {

__device__ __forceinline__ int s471s() { return 0; }

struct Kernel : tsvc::Config<5, 17, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& b = v[0];
    const float c = v[1];
    const float d = v[2];
    const float e = v[3];
    float& x = v[4];
    x = b + d * d;
    s471s();
    b = c + d * e;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts128_s471_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts128_s471", argc, argv);
}
