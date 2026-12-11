// TSVC ts020_s126 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Column recurrence preserves the original flat input cursor.
#include "tsvc_benchmark.cuh"

extern "C" float ts020_s126_fp32(float *bb, float *cc, float *flat_2d_array, int m);

namespace {

struct Kernel : tsvc::Config<3, 1, 7> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* bb = data.f[0];
    const float* cc = data.f[1];
    const float* flat_2d_array = data.f[2];
    int k;

        k = 1;
        for (int i = 0; i < m; i++) {
            for (int j = 1; j < m; j++) {
                bb[(j) * m + (i)] = bb[(j-1) * m + (i)] + flat_2d_array[k-1] * cc[(j) * m + (i)];
                ++k;
            }
            ++k;
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts020_s126_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts020_s126", argc, argv);
}
