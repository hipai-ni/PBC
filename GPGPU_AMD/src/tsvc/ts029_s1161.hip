// TSVC ts029_s1161 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts029_s1161_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const auto e = tsvc::load_packet(in.f[4], i4);
    const bool tail_active = 4 * i4 + 4 < n;
    const auto va = make_float4(c.x < 0.0f ? a.x : c.x + d.x * e.x,
                                c.y < 0.0f ? a.y : c.y + d.y * e.y,
                                c.z < 0.0f ? a.z : c.z + d.z * e.z,
                                (tail_active & (c.w >= 0.0f)) ? c.w + d.w * e.w : a.w);
    const auto vb = make_float4(c.x < 0.0f ? a.x + d.x * d.x : b.x,
                                c.y < 0.0f ? a.y + d.y * d.y : b.y,
                                c.z < 0.0f ? a.z + d.z * d.z : b.z,
                                (tail_active & (c.w < 0.0f)) ? a.w + d.w * d.w : b.w);
    tsvc::store_packet(out.f[0], i4, va);
    tsvc::store_packet(out.f[1], i4, vb);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts029_s1161_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts029_s1161", argc, argv);
}
