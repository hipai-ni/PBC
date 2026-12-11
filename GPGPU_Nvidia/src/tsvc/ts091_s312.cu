// TSVC ts091_s312 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Near-unity factors keep both reduction orders finite.
#include "tsvc_benchmark.cuh"

extern "C" float ts091_s312_fp32(float *a, int n);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool scalar = true;
  static constexpr tsvc::Op op = tsvc::Op::product;
  static constexpr int full_n = 1 << 21;
  static constexpr int items_per_term = 2;

  static float initialize(int, int i, int n, int, float) {
    const float delta = 1.0f / 8192.0f;
    if (i == n - 1) return 1.0f + delta;
    return 1.0f + ((i & 1) ? -delta : delta);
  }

  __host__ __device__ static int domain(int n, int m) { return n / 2; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    return a0[2 * i] * a0[2 * i + 1];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts091_s312_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts091_s312", argc, argv);
}
