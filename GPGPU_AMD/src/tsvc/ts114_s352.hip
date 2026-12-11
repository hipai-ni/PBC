// TSVC ts114_s352 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Reduces the five-way dot with a size divisible by five.
#include "tsvc_benchmark.cuh"

extern "C" float ts114_s352_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool scalar = true;
  static constexpr int multiple = 20;
  static constexpr int full_n = 1 << 24;
  static float initialize(int slot, int i, int n, int m, float value) {
    const float a = static_cast<float>(1 + (i / 2) % 8) * 0.125f;
    if (slot == 0) {
      const float signed_a = (i & 1) ? -a : a;
      return i == n - 1 ? signed_a + 0.125f : signed_a;
    }
    return static_cast<float>(1 + (i / 2) % 4) * 0.25f;
  }

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    const float* b0 = in.f[1];
    return a0[i] * b0[i];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts114_s352_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts114_s352", argc, argv);
}
