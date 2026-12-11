// TSVC ts108_s332 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Uses the earliest threshold hit and the reference's no-hit value.
#include "tsvc_benchmark.cuh"

extern "C" float ts108_s332_fp32(float *a, float t, int n, int *out_index);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool status = true;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr tsvc::Op op = tsvc::Op::argmin;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    return a0[i] > 0.25f ? tsvc::Candidate{static_cast<float>(i), i}
                            : tsvc::Candidate{FLT_MAX, -2};
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>& in,
      tsvc::Candidate result, int n, int m, int& status) {
    status = result.index;
    const float value = status >= 0 ? in.f[0][status] : -1.0f;
    return value + static_cast<float>(status);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts108_s332_fp32(data.f[0], 0.25f, n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts108_s332", argc, argv);
}
