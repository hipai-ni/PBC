// TSVC ts058_s3251 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts058_s3251_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 11, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto e = tsvc::load_packet(in.f[4], i4);
    const float first = base ? in.f[1][base - 1] + in.f[2][base - 1] : in.f[0][0];
    const auto a = make_float4(first, b.x + c.x, b.y + c.y, b.z + c.z);
    const bool tail = base + 4 == n;
    const auto next_b = make_float4(c.x * e.x, c.y * e.y, c.z * e.z, tail ? b.w : c.w * e.w);
    const auto next_d = make_float4(a.x * e.x, a.y * e.y, a.z * e.z,
                                   tail ? in.f[3][n - 1] : a.w * e.w);
    tsvc::store_packet(out.f[0], i4, a);
    tsvc::store_packet(out.f[1], i4, next_b);
    tsvc::store_packet(out.f[3], i4, next_d);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts058_s3251_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts058_s3251", argc, argv);
}
