// TSVC ts025_s141 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Triangular packed layout retains its original address order.
#include "tsvc_benchmark.cuh"

extern "C" float ts025_s141_fp32(float *bb, float *flat_2d_array, int m);

namespace {

struct Kernel : tsvc::Config<2, 2, 3> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* bb = data.f[0];
    float* flat_2d_array = data.f[1];
    int k;

        for (int i = 0; i < m; i++) {
            k = (i+1) * ((i+1) - 1) / 2 + (i+1)-1;
            for (int j = i; j < m; j++) {
                flat_2d_array[k] += bb[(j) * m + (i)];
                k += j+1;
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts025_s141_fp32(data.f[0], data.f[1], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts025_s141", argc, argv);
}
