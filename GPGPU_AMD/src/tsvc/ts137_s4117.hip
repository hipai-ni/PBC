// TSVC ts137_s4117 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts137_s4117_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float* c0 = in.f[2];
    const float d = v[3];
    a = b + c0[i / 2] * d;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts137_s4117_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts137_s4117", argc, argv);
}
