// TSVC ts087_s2102 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts087_s2102_fp32(float *aa, int m);

namespace {

struct Kernel : tsvc::Config<1, 1, 1> {
  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& aa = v[0];
    aa = i / m == i % m ? 1.0f : 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts087_s2102_fp32(data.f[0], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts087_s2102", argc, argv);
}
