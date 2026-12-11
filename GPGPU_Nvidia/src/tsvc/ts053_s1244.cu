// TSVC ts053_s1244 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts053_s1244_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 9, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const bool tail = base + 4 == n;
    const auto next_a = make_float4(b.x + c.x * c.x + b.x * b.x + c.x,
        b.y + c.y * c.y + b.y * b.y + c.y, b.z + c.z * c.z + b.z * b.z + c.z,
        tail ? a.w : b.w + c.w * c.w + b.w * b.w + c.w);
    const auto next_d = make_float4(next_a.x + a.y, next_a.y + a.z, next_a.z + a.w,
                                   tail ? in.f[3][n - 1] : next_a.w + in.f[0][base + 4]);
    tsvc::store_packet(out.f[0], i4, next_a);
    tsvc::store_packet(out.f[3], i4, next_d);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts053_s1244_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts053_s1244", argc, argv);
}
