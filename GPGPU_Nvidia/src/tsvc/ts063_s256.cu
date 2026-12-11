// TSVC ts063_s256 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Preserves repeated vector recurrence and matrix update order.
#include "tsvc_benchmark.cuh"

extern "C" float ts063_s256_fp32(float *a, float *d, float *aa, float *bb, int n, int m);

namespace {

struct Kernel : tsvc::Config<4, 5, 12> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* d = data.f[1];
    float* aa = data.f[2];
    const float* bb = data.f[3];
    (void)n;

        for (int i = 0; i < m; i++) {
            for (int j = 1; j < m; j++) {
                a[j] = (float)1.0 - a[j - 1];
                aa[(j) * m + (i)] = a[j] + bb[(j) * m + (i)]*d[j];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts063_s256_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts063_s256", argc, argv);
}
