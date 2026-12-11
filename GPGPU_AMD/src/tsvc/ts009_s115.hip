// TSVC ts009_s115 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Each triangular forward update uses the latest a[j].
#include "tsvc_benchmark.cuh"

extern "C" float ts009_s115_fp32(float *a, float *aa, int n, int m);

namespace {

struct Kernel : tsvc::Config<2, 1, 2> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* aa = data.f[1];
    (void)n;

        for (int j = 0; j < m; j++) {
            for (int i = j+1; i < m; i++) {
                a[i] -= aa[(j) * m + (i)] * a[j];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts009_s115_fp32(data.f[0], data.f[1], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts009_s115", argc, argv);
}
