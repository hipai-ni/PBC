// TSVC ts132_s4112 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts132_s4112_fp32(float *a, float *b, const int *ip, float s, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr bool indices = true;

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const int* ip = in.index;
    a += b0[ip[i]] * 1.25f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts132_s4112_fp32(data.f[0], data.f[1], data.index, 1.25f, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts132_s4112", argc, argv);
}
