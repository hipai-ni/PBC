// TSVC ts008_s114 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Triangular dependency fixture; independent matrices retain the lower-triangle traversal.
#include "tsvc_benchmark.cuh"

extern "C" float ts008_s114_fp32(float *aa, float *bb, int m);

namespace {

struct Kernel : tsvc::Config<2, 1, 3> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* aa = data.f[0];
    const float* bb = data.f[1];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < i; j++) {
                aa[(i) * m + (j)] = aa[(j) * m + (i)] + bb[(i) * m + (j)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts008_s114_fp32(data.f[0], data.f[1], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts008_s114", argc, argv);
}
