// TSVC ts119_s423 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Uses the reference's N=80 and overlapping offset of 64.
#include "tsvc_benchmark.cuh"

extern "C" float ts119_s423_fp32(float *a, float *flat_2d_array, int n, int m);

namespace {

struct Kernel : tsvc::Config<2, 2, 2> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr int batch_n = 80;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* flat_2d_array = data.f[1];
    (void)m;
    float *xx = NULL;
    int vl = 64;
    xx = flat_2d_array + vl;

        for (int i = 0; i < n - 1; i++) {
            flat_2d_array[i+1] = xx[i] + a[i];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts119_s423_fp32(data.f[0], data.f[1], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts119_s423", argc, argv);
}
