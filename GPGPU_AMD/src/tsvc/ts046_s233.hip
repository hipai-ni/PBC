// TSVC ts046_s233 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Column and row recurrences within each independent matrix.
#include "tsvc_benchmark.cuh"

extern "C" float ts046_s233_fp32(float *aa, float *bb, float *cc, int m);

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
                bb[(j) * m + (i)] = bb[(j) * m + (i-1)] + cc[(j) * m + (i)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts046_s233_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts046_s233", argc, argv);
}
