// TSVC ts057_s2251 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts057_s2251_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const auto e = tsvc::load_packet(in.f[4], i4);
    const float first = base ? in.f[1][base - 1] + in.f[2][base - 1] : 0.0f;
    const auto a = make_float4(first * e.x, (b.x + c.x) * e.y, (b.y + c.y) * e.z, (b.z + c.z) * e.w);
    tsvc::store_packet(out.f[0], i4, a);
    tsvc::store_packet(out.f[1], i4, make_float4(a.x + d.x, a.y + d.y, a.z + d.z, a.w + d.w));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts057_s2251_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts057_s2251", argc, argv);
}
