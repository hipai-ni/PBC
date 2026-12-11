// TSVC ts047_s2233 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Both recurrence streams use the reference's traversal.
#include "tsvc_benchmark.cuh"

extern "C" float ts047_s2233_fp32(float *aa, float *bb, float *cc, int m);

namespace {

struct Kernel : tsvc::Config<3, 3, 7> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* aa = data.f[0];
    float* bb = data.f[1];
    const float* cc = data.f[2];
        for (int i = 1; i < m; i++) {
            for (int j = 1; j < m; j++) {
                aa[(j) * m + (i)] = aa[(j-1) * m + (i)] + cc[(j) * m + (i)];
            }
            for (int j = 1; j < m; j++) {
                bb[(i) * m + (j)] = bb[(i-1) * m + (j)] + cc[(i) * m + (j)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts047_s2233_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts047_s2233", argc, argv);
}
