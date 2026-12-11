// TSVC ts003_s1111 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Even outputs use the half-length inputs.
#include "tsvc_benchmark.cuh"

extern "C" float ts003_s1111_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const float* c0 = in.f[2];
    const float* d0 = in.f[3];
    if ((i & 1) == 0) {
      const int j = i / 2;
      const float x = b0[j], y = c0[j], z = d0[j];
      a = y * x + z * x + y * y + z * x + z * y;
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts003_s1111_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts003_s1111", argc, argv);
}
