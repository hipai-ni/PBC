// TSVC ts048_s235 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Vector update supplies the coefficient for its matrix column.
#include "tsvc_benchmark.cuh"

extern "C" float ts048_s235_fp32(float *a, float *b, float *c, float *aa, float *bb, int n, int m);

namespace {

struct Kernel : tsvc::Config<5, 9, 24> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    float* aa = data.f[3];
    const float* bb = data.f[4];
    (void)n;

        for (int i = 0; i < m; i++) {
            a[i] += b[i] * c[i];
            for (int j = 1; j < m; j++) {
                aa[(j) * m + (i)] = aa[(j-1) * m + (i)] + bb[(j) * m + (i)] * a[i];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts048_s235_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts048_s235", argc, argv);
}
