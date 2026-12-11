// TSVC ts085_s293 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts085_s293_fp32(float *a, int n);

namespace {

struct Kernel : tsvc::Config<1, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    a = a0[0];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts085_s293_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts085_s293", argc, argv);
}
