// TSVC ts097_s318 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Equal absolute values prefer the first C index.
#include "tsvc_benchmark.cuh"

extern "C" float ts097_s318_fp32(float *a, int inc, int n, int *out_index);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool status = true;
  static constexpr bool scalar = true;
  static constexpr tsvc::Op op = tsvc::Op::argmax;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    return {fabsf(a0[i]), i};
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>& in,
      tsvc::Candidate result, int n, int m, int& status) {
    status = result.index;
    return result.value + static_cast<float>(status);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts097_s318_fp32(data.f[0], 1, n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts097_s318", argc, argv);
}
