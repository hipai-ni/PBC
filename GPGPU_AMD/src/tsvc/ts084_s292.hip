// TSVC ts084_s292 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts084_s292_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const float b = v[1];
    const int left = i == 0 ? n - 1 : i - 1;
    const int left2 = i < 2 ? n + i - 2 : i - 2;
    a = (b + b0[left] + b0[left2]) * 0.333f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts084_s292_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts084_s292", argc, argv);
}
