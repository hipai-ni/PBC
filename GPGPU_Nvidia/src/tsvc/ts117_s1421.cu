// TSVC ts117_s1421 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Reads the upper-half alias while a batch of independent vectors runs.
#include "tsvc_benchmark.cuh"

extern "C" float ts117_s1421_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 2, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* b = data.f[1];
    float *xx = NULL;
    xx = &b[n/2];

        for (int i = 0; i < n/2; i++) {
            b[i] = xx[i] + a[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts117_s1421_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts117_s1421", argc, argv);
}
