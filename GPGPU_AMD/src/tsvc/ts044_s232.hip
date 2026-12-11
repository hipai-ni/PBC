// TSVC ts044_s232 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Triangular repeated-square recurrence with finite fractional inputs.
#include "tsvc_benchmark.cuh"

extern "C" float ts044_s232_fp32(float *aa, float *bb, int m);

namespace {

struct Kernel : tsvc::Config<2, 1, 3> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* aa = data.f[0];
    const float* bb = data.f[1];
        for (int j = 1; j < m; j++) {
            for (int i = 1; i <= j; i++) {
                aa[(j) * m + (i)] = aa[(j) * m + (i-1)]*aa[(j) * m + (i-1)]+bb[(j) * m + (i)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts044_s232_fp32(data.f[0], data.f[1], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts044_s232", argc, argv);
}
