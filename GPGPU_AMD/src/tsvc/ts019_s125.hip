// TSVC ts019_s125 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts019_s125_fp32(float *aa, float *bb, float *cc, float *flat_2d_array, int m);

namespace {

struct Kernel : tsvc::Config<4, 8, 15> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    const float aa = v[0];
    const float bb = v[1];
    const float cc = v[2];
    float& flat_2d_array = v[3];
    flat_2d_array = aa + bb * cc;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts019_s125_fp32(data.f[0], data.f[1], data.f[2], data.f[3], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts019_s125", argc, argv);
}
