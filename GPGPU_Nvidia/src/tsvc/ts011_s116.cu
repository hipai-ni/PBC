// TSVC ts011_s116 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Five-wide ordered update with the reference's N=40.
#include "tsvc_benchmark.cuh"

extern "C" float ts011_s116_fp32(float *a, int n);

namespace {

struct Kernel : tsvc::Config<1, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr int batch_n = 40;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
        for (int i = 0; i < n - 5; i += 5) {
            a[i] = a[i + 1] * a[i];
            a[i + 1] = a[i + 2] * a[i + 1];
            a[i + 2] = a[i + 3] * a[i + 2];
            a[i + 3] = a[i + 4] * a[i + 3];
            a[i + 4] = a[i + 5] * a[i + 4];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts011_s116_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts011_s116", argc, argv);
}
