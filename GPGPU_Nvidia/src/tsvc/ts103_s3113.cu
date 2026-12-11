// TSVC ts103_s3113 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts103_s3113_fp32(float *a, int n);

namespace {

struct Kernel : tsvc::Config<1, 0, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool scalar = true;
  static constexpr tsvc::Op op = tsvc::Op::maximum;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    const float* a0 = in.f[0];
    return fabsf(a0[i]);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts103_s3113_fp32(data.f[0], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts103_s3113", argc, argv);
}
