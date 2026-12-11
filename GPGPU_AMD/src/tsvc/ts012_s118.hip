// TSVC ts012_s118 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Triangular recurrence consumes previously updated vector values.
#include "tsvc_benchmark.cuh"

extern "C" float ts012_s118_fp32(float *a, float *bb, int n, int m);

namespace {

struct Kernel : tsvc::Config<2, 1, 2> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* bb = data.f[1];
    (void)n;

        for (int i = 1; i < m; i++) {
            for (int j = 0; j <= i - 1; j++) {
                a[i] += bb[(j) * m + (i)] * a[i-j-1];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts012_s118_fp32(data.f[0], data.f[1], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts012_s118", argc, argv);
}
