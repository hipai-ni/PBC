// TSVC ts051_s243 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts051_s243_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const auto e = tsvc::load_packet(in.f[4], i4);
    const bool tail = base + 4 == n;
    const auto next_b = make_float4((b.x + c.x * d.x) + d.x * e.x, (b.y + c.y * d.y) + d.y * e.y,
        (b.z + c.z * d.z) + d.z * e.z, tail ? b.w : (b.w + c.w * d.w) + d.w * e.w);
    const auto next_a = make_float4(next_b.x + a.y * d.x, next_b.y + a.z * d.y, next_b.z + a.w * d.z,
                                   tail ? a.w : next_b.w + in.f[0][base + 4] * d.w);
    tsvc::store_packet(out.f[0], i4, next_a);
    tsvc::store_packet(out.f[1], i4, next_b);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts051_s243_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts051_s243", argc, argv);
}
