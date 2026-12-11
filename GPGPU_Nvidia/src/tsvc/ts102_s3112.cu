// TSVC ts102_s3112 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The ordered prefix sums and final scalar are both verified.
#include "tsvc_benchmark.cuh"

extern "C" float ts102_s3112_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 2, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr bool scalar = true;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* b = data.f[1];
    float sum;

        sum = (float)0.0;
        for (int i = 0; i < n; i++) {
            sum += a[i];
            b[i] = sum;
        }
    return (float)(sum);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts102_s3112_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts102_s3112", argc, argv);
}
