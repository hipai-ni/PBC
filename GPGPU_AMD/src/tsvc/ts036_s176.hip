// TSVC ts036_s176 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Convolution-like nested accumulation retains the C update order.
#include "tsvc_benchmark.cuh"

extern "C" float ts036_s176_fp32(float *a, float *b, float *c, int n);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    int half_n = n / 2;
    for (int j = 0; j < half_n; j++) {
        for (int i = 0; i < half_n; i++) {
            a[i] += b[i + half_n - j - 1] * c[j];
        }
    }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts036_s176_fp32(data.f[0], data.f[1], data.f[2], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts036_s176", argc, argv);
}
