// TSVC ts111_s343 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Column-major conditional packing preserves C traversal order.
#include "tsvc_benchmark.cuh"

extern "C" float ts111_s343_fp32(float *aa, float *bb, float *flat_2d_array, int m);

namespace {

struct Kernel : tsvc::Config<3, 4, 7> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* aa = data.f[0];
    const float* bb = data.f[1];
    float* flat_2d_array = data.f[2];
    int k;

        k = -1;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                if (bb[(j) * m + (i)] > (float)0.) {
                    k++;
                    flat_2d_array[k] = aa[(j) * m + (i)];
                }
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts111_s343_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts111_s343", argc, argv);
}
