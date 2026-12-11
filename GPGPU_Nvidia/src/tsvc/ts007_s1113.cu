// TSVC ts007_s1113 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The second half reads the pivot after its one update.
#include "tsvc_benchmark.cuh"

extern "C" float ts007_s1113_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float* a0 = in.f[0];
    float& a = v[0];
    const float* b0 = in.f[1];
    const float b = v[1];
    const int pivot = n / 2;
    const float base = a0[pivot];
    a = i <= pivot ? base + b : (base + b0[pivot]) + b;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts007_s1113_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts007_s1113", argc, argv);
}
