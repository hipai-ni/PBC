// TSVC ts090_s31111 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Eight groups of four retain the reference helper's summation order.
#include "tsvc_benchmark.cuh"

extern "C" float ts090_s31111_fp32(float *a, int n);

namespace {

__device__ __forceinline__ float test(const float *A) {
    float s = 0.0f;
    for (int i = 0; i < 4; i++) {
        s += A[i];
    }
    return s;
}

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr bool scalar = true;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    (void)n;
    float sum;

        sum = (float)0.;
        sum += test(a);
        sum += test(&a[4]);
        sum += test(&a[8]);
        sum += test(&a[12]);
        sum += test(&a[16]);
        sum += test(&a[20]);
        sum += test(&a[24]);
        sum += test(&a[28]);
    return (float)(sum);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts090_s31111_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts090_s31111", argc, argv);
}
