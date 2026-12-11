// TSVC ts115_s353 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Gather with a common scalar and sizes divisible by five.
#include "tsvc_benchmark.cuh"

extern "C" float ts115_s353_fp32(float *a, float *b, float *c, const int *ip, int n);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  static constexpr bool indices = true;
  static constexpr int multiple = 20;

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const float* c0 = in.f[2];
    const int* ip = in.index;
    a += c0[0] * b0[ip[i]];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts115_s353_fp32(data.f[0], data.f[1], data.f[2], data.index, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts115_s353", argc, argv);
}
