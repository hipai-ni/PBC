// TSVC ts094_s315 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Verifies the regenerated array, first maximum index and checksum.
#include "tsvc_benchmark.cuh"

extern "C" float ts094_s315_fp32(float *a, int n, int *out_index);

namespace {

struct Kernel : tsvc::Config<1, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool status = true;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr tsvc::Op op = tsvc::Op::argmax;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    float* a1 = out.f[0];
    const float v = static_cast<float>((i * 7) % n);
    a1[i] = v;
    return {v, i};
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>& in,
      tsvc::Candidate result, int n, int m, int& status) {
    status = result.index;
    return result.value + static_cast<float>(status);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts094_s315_fp32(data.f[0], n, &status);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts094_s315", argc, argv);
}
