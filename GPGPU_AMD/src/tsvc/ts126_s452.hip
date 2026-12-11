// TSVC ts126_s452 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts126_s452_fp32(float *a, float *b, float *c, int n);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float c = v[2];
    a = b + c * static_cast<float>(i + 1);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts126_s452_fp32(data.f[0], data.f[1], data.f[2], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts126_s452", argc, argv);
}
