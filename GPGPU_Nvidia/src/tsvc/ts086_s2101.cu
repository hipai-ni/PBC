// TSVC ts086_s2101 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Dense staging preserves the unmodified off-diagonal elements.
#include "tsvc_benchmark.cuh"

extern "C" float ts086_s2101_fp32(float *aa, float *bb, float *cc, int m);

namespace {

struct Kernel : tsvc::Config<3, 1, 7> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& aa = v[0];
    const float bb = v[1];
    const float cc = v[2];
    if (i / m == i % m) aa += bb * cc;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts086_s2101_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts086_s2101", argc, argv);
}
