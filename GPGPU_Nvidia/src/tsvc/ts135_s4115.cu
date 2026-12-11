// TSVC ts135_s4115 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Indexed dot over a permutation, with cancellation-safe input pairs.
#include "tsvc_benchmark.cuh"

extern "C" float ts135_s4115_fp32(float *a, float *b, const int *ip, int n);

namespace {

struct Kernel : tsvc::Config<2, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool indices = true;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr bool status = true;
  static constexpr int full_n = 1 << 21;
  static float initialize(int slot, int i, int n, int m, float value) {
    if (slot == 0) {
      const float a = static_cast<float>(1 + (i / 2) % 8) * 0.125f;
      const float signed_a = (i & 1) ? -a : a;
      return i == n - 1 ? signed_a + 0.125f : signed_a;
    }
    return static_cast<float>(1 + (i % 8) / 2) * 0.25f;
  }

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    const float* b0 = in.f[1];
    const int* ip = in.index;
    return a0[i] * b0[ip[i]];
  }

  __device__ __forceinline__ static float finish(const tsvc::Arrays<Kernel>&,
      float sum, int, int, int& status) {
    status = 0;
    return sum;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int, int& status) {
    // The C API returns zero and discards its local sum. Check the API result
    // and independently check the nonzero dot product actually timed on GPU.
    status = ts135_s4115_fp32(data.f[0], data.f[1], data.index, n) != 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
      sum += data.f[0][i] * data.f[1][data.index[i]];
    }
    return sum;
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts135_s4115", argc, argv);
}
