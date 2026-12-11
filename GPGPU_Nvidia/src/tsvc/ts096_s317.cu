// TSVC ts096_s317 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Measures independent chains of multiplications by 0.99.
#include "tsvc_benchmark.cuh"

extern "C" float ts096_s317_fp32(int n);

namespace {

struct Kernel : tsvc::Config<0, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;
  static constexpr bool scalar = true;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float q = 1.0f;
    #if defined(__HIPCC__)
    asm volatile("" : "+v"(q));
    #else
    asm volatile("" : "+f"(q));
    #endif
    for (int i = 0; i < n / 2; ++i) q *= 0.99f;
    return q;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts096_s317_fp32(n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts096_s317", argc, argv);
}
