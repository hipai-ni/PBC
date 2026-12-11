// TSVC ts015_s121 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts015_s121_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const int at = 4 * i4 + 4;
    const float tail = at < n ? in.f[0][at] + b.w : a.w;
    tsvc::store_packet(out.f[0], i4, make_float4(a.y + b.x, a.z + b.y, a.w + b.z, tail));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts015_s121_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts015_s121", argc, argv);
}
