// TSVC ts066_s261 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts066_s261_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 5, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int base = 4 * i4;
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto d = tsvc::load_packet(in.f[3], i4);
    const auto product = make_float4(c.x * d.x, c.y * d.y, c.z * d.z, c.w * d.w);
    const float previous = base ? in.f[2][base - 1] * in.f[3][base - 1] : 0.0f;
    tsvc::store_packet(out.f[0], i4, make_float4(
        base ? (a.x + b.x) + previous : a.x, (a.y + b.y) + (base ? product.x : c.x),
        (a.z + b.z) + product.y, (a.w + b.w) + product.z));
    tsvc::store_packet(out.f[2], i4, make_float4(base ? product.x : c.x, product.y, product.z, product.w));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts066_s261_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts066_s261", argc, argv);
}
