// TSVC ts039_s1213 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts039_s1213_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const bool tail = base + 4 == n;
    const float head = base ? a.x * in.f[3][base - 1] + c.x : a.x;
    const float a1 = (base ? a.y * d.x : b.x) + c.y;
    const auto next_a = make_float4(head, a1, a.z * d.y + c.z, tail ? a.w : a.w * d.z + c.w);
    const auto next_b = make_float4(base ? a.y * d.x : b.x, a.z * d.y, a.w * d.z,
                                   tail ? b.w : in.f[0][base + 4] * d.w);
    tsvc::store_packet(out.f[0], i4, next_a);
    tsvc::store_packet(out.f[1], i4, next_b);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts039_s1213_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts039_s1213", argc, argv);
}
