// TSVC ts136_s4116 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Reads only the specified row and the first M-1 indexed products.
#include "tsvc_benchmark.cuh"

extern "C" float ts136_s4116_fp32(float *a, float *aa, const int *ip, int j_row, int inc, int n, int m);

namespace {

struct Kernel : tsvc::Config<2, 0, 2> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool indices = true;
  static constexpr bool scalar = true;
  static constexpr int smem_threads = 32;
  static constexpr bool single_block_full_reduce = true;
  static int index(int i, int n, int m) {
    return (7 * i + 3) % m;
  }

  __host__ __device__ static int domain(int n, int m) { return m - 1; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    const float* aa0 = in.f[1];
    const int* ip = in.index;
    return a0[i + 1] * aa0[(m / 2 - 1) * m + ip[i]];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts136_s4116_fp32(data.f[0], data.f[1], data.index, m / 2, 1, n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts136_s4116", argc, argv);
}
