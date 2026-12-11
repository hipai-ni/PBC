// TSVC ts037_s211 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Propagates the previous b update without cross-thread writes.
#include "tsvc_benchmark.cuh"

extern "C" float ts037_s211_fp32(float *a, float *b, float *c, float *d, float *e, int n);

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
    const auto a = (i4 == 0 || base + 4 == n) ? tsvc::load_packet(in.f[0], i4)
                                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float av[4] = {a.x, a.y, a.z, a.w};
    float bv[4] = {b.x, b.y, b.z, b.w};
    const float cv[4] = {c.x, c.y, c.z, c.w};
    const float dv[4] = {d.x, d.y, d.z, d.w};
    const float ev[4] = {e.x, e.y, e.z, e.w};
    const float d_left[4] = {base ? in.f[3][base - 1] : 0.0f, d.x, d.y, d.z};
    const float e_left[4] = {base ? in.f[4][base - 1] : 0.0f, e.x, e.y, e.z};
    const float b_right[4] = {b.y, b.z, b.w, base + 4 < n ? in.f[1][base + 4] : 0.0f};
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const int i = base + lane;
      if (i > 0 && i + 1 < n) {
        const float prev = i == 1 ? b.x : bv[lane] - e_left[lane] * d_left[lane];
        av[lane] = prev + cv[lane] * dv[lane];
        bv[lane] = b_right[lane] - ev[lane] * dv[lane];
      }
    }
    tsvc::store_packet(out.f[0], i4, make_float4(av[0], av[1], av[2], av[3]));
    tsvc::store_packet(out.f[1], i4, make_float4(bv[0], bv[1], bv[2], bv[3]));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts037_s211_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts037_s211", argc, argv);
}
