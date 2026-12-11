// TSVC ts078_s2710 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts078_s2710_fp32(float *a, float *b, float *c, float *d, float *e, float x_thresh, int n);

namespace {

struct Kernel : tsvc::Config<5, 7, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    float& b = v[1];
    float& c = v[2];
    const float d = v[3];
    const float e = v[4];
    if (a > b) {
      a += b * d;
      if (n > 10) c += d * d;
      else c = d * e + 1.0f;
    } else {
      b = a + e * e;
      c = a + d * d;
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts078_s2710_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], 0.5f, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts078_s2710", argc, argv);
}
