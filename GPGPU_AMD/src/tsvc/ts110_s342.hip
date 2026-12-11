// TSVC ts110_s342 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Conditional unpack uses a per-instance cursor.
#include "tsvc_benchmark.cuh"

extern "C" float ts110_s342_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    int j = 0;

        j = -1;
        for (int i = 0; i < n; i++) {
            if (a[i] > (float)0.) {
                j++;
                a[i] = b[j];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts110_s342_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts110_s342", argc, argv);
}
