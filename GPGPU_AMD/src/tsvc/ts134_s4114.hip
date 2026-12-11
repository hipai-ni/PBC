// TSVC ts134_s4114 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts134_s4114_fp32(float *a, float *b, float *c, float *d, const int *ip, int n1, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  static constexpr bool indices = true;

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float* c0 = in.f[2];
    const float d = v[3];
    const int* ip = in.index;
    a = b + c0[n - 1 - ip[i]] * d;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts134_s4114_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.index, 1, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts134_s4114", argc, argv);
}
