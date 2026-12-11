// TSVC ts016_s122 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The fixture fixes n1=n3=1.
#include "tsvc_benchmark.cuh"

extern "C" float ts016_s122_fp32(float *a, float *b, int n1, int n3, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], n / 4 - 1 - i4);
    tsvc::store_packet(out.f[0], i4, make_float4(a.x + b.w, a.y + b.z, a.z + b.y, a.w + b.x));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts016_s122_fp32(data.f[0], data.f[1], 1, 1, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts016_s122", argc, argv);
}
