// TSVC ts030_s162 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The public case uses k=1.
#include "tsvc_benchmark.cuh"

extern "C" float ts030_s162_fp32(float *a, float *b, float *c, int k, int n);

namespace {

struct Kernel : tsvc::Config<3, 1, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const int at = 4 * i4 + 4;
    const float tail = at < n ? in.f[0][at] + b.w * c.w : a.w;
    tsvc::store_packet(out.f[0], i4, make_float4(a.y + b.x * c.x, a.z + b.y * c.y,
                                               a.w + b.z * c.z, tail));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts030_s162_fp32(data.f[0], data.f[1], data.f[2], 1, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts030_s162", argc, argv);
}
