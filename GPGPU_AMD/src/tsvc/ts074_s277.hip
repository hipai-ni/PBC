// TSVC ts074_s277 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The preceding a predicate is computed from the immutable input.
#include "tsvc_benchmark.cuh"

extern "C" float ts074_s277_fp32(float *a, float *b, float *c, float *d, float *e, int n);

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
    const float prev_a = base ? in.f[0][base - 1] : 0.0f;
    const float prev_sum = base ? in.f[2][base - 1] + in.f[3][base - 1] * in.f[4][base - 1] : 0.0f;
    const auto next_b = make_float4(prev_a < 0.0f ? prev_sum : b.x,
        a.x < 0.0f ? c.x + d.x * e.x : b.y, a.y < 0.0f ? c.y + d.y * e.y : b.z,
        a.z < 0.0f ? c.z + d.z * e.z : b.w);
    const auto next_a = make_float4(
        ((a.x < 0.0f) & (next_b.x < 0.0f)) ? a.x + c.x * d.x : a.x,
        ((a.y < 0.0f) & (next_b.y < 0.0f)) ? a.y + c.y * d.y : a.y,
        ((a.z < 0.0f) & (next_b.z < 0.0f)) ? a.z + c.z * d.z : a.z,
        ((base + 4 < n) & (a.w < 0.0f) & (next_b.w < 0.0f)) ? a.w + c.w * d.w : a.w);
    tsvc::store_packet(out.f[0], i4, next_a);
    tsvc::store_packet(out.f[1], i4, next_b);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts074_s277_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts074_s277", argc, argv);
}
