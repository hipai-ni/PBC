// TSVC ts021_s127 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts021_s127_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float* b0 = in.f[1];
    const float* c0 = in.f[2];
    const float* d0 = in.f[3];
    const float* e0 = in.f[4];
    const int j = i / 2;
    a = b0[j] + ((i & 1) ? d0[j] * e0[j] : c0[j] * d0[j]);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts021_s127_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts021_s127", argc, argv);
}
