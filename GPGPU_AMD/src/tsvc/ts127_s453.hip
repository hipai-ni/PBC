// TSVC ts127_s453 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The step of two is exactly representable at the benchmark scales.
#include "tsvc_benchmark.cuh"

extern "C" float ts127_s453_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    a = (2.0f * static_cast<float>(i + 1)) * b;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts127_s453_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts127_s453", argc, argv);
}
