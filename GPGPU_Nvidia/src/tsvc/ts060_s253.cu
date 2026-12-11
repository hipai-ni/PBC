// TSVC ts060_s253 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts060_s253_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 5, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    float& c = v[2];
    const float d = v[3];
    if (a > b) {
      const float delta = a - b * d;
      c += delta;
      a = delta;
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts060_s253_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts060_s253", argc, argv);
}
