// TSVC ts118_s422 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Uses the original offsets of four and eight.
#include "tsvc_benchmark.cuh"

extern "C" float ts118_s422_fp32(float *a, float *flat_2d_array, int n, int m);

namespace {

struct Kernel : tsvc::Config<2, 2, 2> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* flat_2d_array = data.f[1];
    (void)m;
    float *xx = NULL;
    xx = flat_2d_array + 4;

        for (int i = 0; i < n; i++) {
            xx[i] = flat_2d_array[i + 8] + a[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts118_s422_fp32(data.f[0], data.f[1], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts118_s422", argc, argv);
}
