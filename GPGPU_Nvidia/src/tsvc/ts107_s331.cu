// TSVC ts107_s331 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Reduces to the last negative index, including the -1 sentinel.
#include "tsvc_benchmark.cuh"

extern "C" float ts107_s331_fp32(float *a, int n, int *out_index);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool status = true;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr tsvc::Op op = tsvc::Op::argmax;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    const int last = a0[i] < 0.0f ? i : -1;
    return {static_cast<float>(last), last};
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>& in,
      tsvc::Candidate result, int n, int m, int& status) {
    status = result.index;
    return static_cast<float>(status);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts107_s331_fp32(data.f[0], n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts107_s331", argc, argv);
}
