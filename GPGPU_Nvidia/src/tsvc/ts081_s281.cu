// TSVC ts081_s281 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The second half recomputes the first-half mirror update in C evaluation order.
#include "tsvc_benchmark.cuh"

extern "C" float ts081_s281_fp32(float *a, float *b, float *c, int n);

namespace {

struct Kernel : tsvc::Config<3, 3, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int mirror_i4 = n / 4 - 1 - i4;
    const auto b = tsvc::load_packet(in.f[1], i4);
    const auto c = tsvc::load_packet(in.f[2], i4);
    const auto mirrored = tsvc::load_packet(in.f[0], mirror_i4);
    auto left = make_float4(mirrored.w, mirrored.z, mirrored.y, mirrored.x);
    if (i4 >= n / 8) {
      const auto a = tsvc::load_packet(in.f[0], i4);
      const auto mb = tsvc::load_packet(in.f[1], mirror_i4);
      const auto mc = tsvc::load_packet(in.f[2], mirror_i4);
      left = make_float4((a.x + mb.w * mc.w) - 1.0f, (a.y + mb.z * mc.z) - 1.0f,
                         (a.z + mb.y * mc.y) - 1.0f, (a.w + mb.x * mc.x) - 1.0f);
    }
    const auto x = make_float4(left.x + b.x * c.x, left.y + b.y * c.y,
                               left.z + b.z * c.z, left.w + b.w * c.w);
    tsvc::store_packet(out.f[0], i4, make_float4(x.x - 1.0f, x.y - 1.0f, x.z - 1.0f, x.w - 1.0f));
    tsvc::store_packet(out.f[1], i4, x);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts081_s281_fp32(data.f[0], data.f[1], data.f[2], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts081_s281", argc, argv);
}
