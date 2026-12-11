// TSVC ts038_s212 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts038_s212_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const int at = 4 * i4 + 4;
    const bool next = at < n;
    const float tail = next ? b.w + in.f[0][at] * d.w : b.w;
    tsvc::store_packet(out.f[0], i4, make_float4(a.x * c.x, a.y * c.y, a.z * c.z, next ? a.w * c.w : a.w));
    tsvc::store_packet(out.f[1], i4, make_float4(b.x + a.y * d.x, b.y + a.z * d.y, b.z + a.w * d.z, tail));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts038_s212_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts038_s212", argc, argv);
}
