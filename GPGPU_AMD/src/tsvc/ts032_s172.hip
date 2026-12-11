// TSVC ts032_s172 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The public case uses n1=n3=1.
#include "tsvc_benchmark.cuh"

extern "C" float ts032_s172_fp32(float *a, float *b, int n1, int n3, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    a += b;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts032_s172_fp32(data.f[0], data.f[1], 1, 1, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts032_s172", argc, argv);
}
