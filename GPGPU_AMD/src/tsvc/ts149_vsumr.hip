// TSVC ts149_vsumr FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Alternating full-size FP32 sum with a nonzero residual.
#include "tsvc_benchmark.cuh"

extern "C" float ts149_vsumr_fp32(float *a, int n);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool scalar = true;
  static constexpr int full_n = 1 << 24;
  static float initialize(int slot, int i, int n, int m, float value) {
    const float amplitude = static_cast<float>(1 + (i / 2) % 8) * 0.125f;
    const float alternating = (i & 1) ? -amplitude : amplitude;
    return i == n - 1 ? alternating + 0.125f : alternating;
  }

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    return a0[i];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts149_vsumr_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts149_vsumr", argc, argv);
}
