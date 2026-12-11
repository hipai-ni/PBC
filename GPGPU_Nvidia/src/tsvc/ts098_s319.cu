// TSVC ts098_s319 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Both updated arrays and the combined sum are checked.
#include "tsvc_benchmark.cuh"

extern "C" float ts098_s319_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  static constexpr tsvc::Path path = tsvc::Path::reduce;
  static constexpr bool scalar = true;
  static constexpr bool repeated_smem_reduce = true;
  static constexpr int full_n = 1 << 21;

  __host__ __device__ static int domain(int n, int m) { return n; }

  __device__ __forceinline__ static tsvc::Partial<op> term(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i, int n, int m) {
    float* a1 = out.f[0];
    float* b1 = out.f[1];
    const float* c0 = in.f[2];
    const float* d0 = in.f[3];
    const float* e0 = in.f[4];
    const float x = c0[i] + d0[i];
    const float y = c0[i] + e0[i];
    a1[i] = x;
    b1[i] = y;
    return x + y;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts098_s319_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts098_s319", argc, argv);
}
