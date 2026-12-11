// TSVC ts045_s1232 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Triangular traversal with untouched positions preserved.
#include "tsvc_benchmark.cuh"

extern "C" float ts045_s1232_fp32(float *aa, float *bb, float *cc, int m);

namespace {

struct Kernel : tsvc::Config<3, 1, 7> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* aa = data.f[0];
    const float* bb = data.f[1];
    const float* cc = data.f[2];
        for (int j = 0; j < m; j++) {
            for (int i = j; i < m; i++) {
                aa[(i) * m + (j)] = bb[(i) * m + (j)] + cc[(i) * m + (j)];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts045_s1232_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts045_s1232", argc, argv);
}
