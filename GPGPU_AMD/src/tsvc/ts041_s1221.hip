// TSVC ts041_s1221 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Stride-four recurrence with the original boundaries.
#include "tsvc_benchmark.cuh"

extern "C" float ts041_s1221_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 2, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* b = data.f[1];
        for (int i = 4; i < n; i++) {
            b[i] = b[i - 4] + a[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts041_s1221_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts041_s1221", argc, argv);
}
