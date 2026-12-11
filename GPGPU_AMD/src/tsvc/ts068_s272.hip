// TSVC ts068_s272 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts068_s272_fp32(float *a, float *b, float *c, float *d, float *e, float t, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    float& b = v[1];
    const float c = v[2];
    const float d = v[3];
    const float e = v[4];
    if (e >= 0.5f) {
      a += c * d;
      b += c * c;
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts068_s272_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], 0.5f, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts068_s272", argc, argv);
}
