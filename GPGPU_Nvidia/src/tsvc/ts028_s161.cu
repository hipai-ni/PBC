// TSVC ts028_s161 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// A previous negative predicate replaces the next c value with an independent expression.
#include "tsvc_benchmark.cuh"

extern "C" float ts028_s161_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 5, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const auto e = tsvc::load_packet(in.f[4], i4);
    const int base = 4 * i4;
    float av[4] = {a.x, a.y, a.z, a.w};
    float cv[4] = {c.x, c.y, c.z, c.w};
    const float bv[4] = {b.x, b.y, b.z, b.w};
    const float dv[4] = {d.x, d.y, d.z, d.w};
    const float ev[4] = {e.x, e.y, e.z, e.w};
    const float a_left[4] = {base ? in.f[0][base - 1] : 0.0f, a.x, a.y, a.z};
    const float b_left[4] = {base ? in.f[1][base - 1] : 0.0f, b.x, b.y, b.z};
    const float d_left[4] = {base ? in.f[3][base - 1] : 0.0f, d.x, d.y, d.z};
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      if (b_left[lane] < 0.0f)
        cv[lane] = a_left[lane] + d_left[lane] * d_left[lane];
      if (base + lane + 1 < n && bv[lane] >= 0.0f)
        av[lane] = cv[lane] + dv[lane] * ev[lane];
    }
    tsvc::store_packet(out.f[0], i4, make_float4(av[0], av[1], av[2], av[3]));
    tsvc::store_packet(out.f[2], i4, make_float4(cv[0], cv[1], cv[2], cv[3]));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts028_s161_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts028_s161", argc, argv);
}
