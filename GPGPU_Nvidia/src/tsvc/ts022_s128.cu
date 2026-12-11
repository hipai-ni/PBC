// TSVC ts022_s128 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Reads original even slots while writing two disjoint outputs.
#include "tsvc_benchmark.cuh"

extern "C" float ts022_s128_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const float2 d_pair = reinterpret_cast<const float2*>(in.f[3])[i4];
    tsvc::store_packet(out.f[1], i4,
        make_float4((b.x - d_pair.x) + c.x, b.y, (b.z - d_pair.y) + c.z, b.w));
    if (i4 < n / 8) {
      const auto b0 = tsvc::load_packet(in.f[1], 2 * i4);
      const auto b1 = tsvc::load_packet(in.f[1], 2 * i4 + 1);
      const auto d = tsvc::load_packet(in.f[3], i4);
      tsvc::store_packet(out.f[0], i4,
          make_float4(b0.x - d.x, b0.z - d.y, b1.x - d.z, b1.z - d.w));
    } else {
      tsvc::store_packet(out.f[0], i4, tsvc::load_packet(in.f[0], i4));
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts022_s128_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts022_s128", argc, argv);
}
