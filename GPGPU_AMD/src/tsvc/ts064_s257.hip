// TSVC ts064_s257 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Preserves the dependency on the last value from the previous column.
#include "tsvc_benchmark.cuh"

extern "C" float ts064_s257_fp32(float *a, float *aa, float *bb, int n, int m);

namespace {

struct Kernel : tsvc::Config<3, 3, 6> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    float* aa = data.f[1];
    const float* bb = data.f[2];
    (void)n;

        for (int i = 1; i < m; i++) {
            for (int j = 0; j < m; j++) {
                a[i] = aa[(j) * m + (i)] - a[i-1];
                aa[(j) * m + (i)] = a[i] + bb[(j) * m + (i)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts064_s257_fp32(data.f[0], data.f[1], data.f[2], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts064_s257", argc, argv);
}
