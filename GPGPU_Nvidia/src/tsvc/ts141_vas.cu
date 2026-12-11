// TSVC ts141_vas FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// A permutation of indices ensures a single writer for each output.
#include "tsvc_benchmark.cuh"

extern "C" float ts141_vas_fp32(float *a, float *b, const int *ip, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::scatter;
  static constexpr bool indices = true;

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    float* a1 = out.f[0];
    const float* b0 = in.f[1];
    const int* ip = in.index;
    a1[ip[i]] = b0[i];
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts141_vas_fp32(data.f[0], data.f[1], data.index, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts141_vas", argc, argv);
}
