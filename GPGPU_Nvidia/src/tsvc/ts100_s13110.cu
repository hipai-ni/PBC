// TSVC ts100_s13110 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// First row-major maximum and exact flattened output index.
#include "tsvc_benchmark.cuh"

extern "C" float ts100_s13110_fp32(float *aa, int m, int *out_index);

namespace {

struct Kernel : tsvc::Config<1, 0, 1> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool status = true;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr tsvc::Op op = tsvc::Op::argmax;

  __host__ __device__ static int domain(int n, int m) { return m * m; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* aa0 = in.f[0];
    return {aa0[i], i};
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>& in,
      tsvc::Candidate result, int n, int m, int& status) {
    status = result.index;
    return result.value + static_cast<float>(status / m) + static_cast<float>(status % m);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts100_s13110_fp32(data.f[0], m, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts100_s13110", argc, argv);
}
