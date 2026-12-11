// TSVC ts072_s2275 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Independent flattened matrix and vector outputs.
#include "tsvc_benchmark.cuh"

extern "C" float ts072_s2275_fp32(float *a, float *b, float *c, float *d, float *aa, float *bb, float *cc, int n, int m);

namespace {

struct Kernel : tsvc::Config<7, 17, 112> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto aa = tsvc::load_packet(in.f[4], i4);
    const auto bb = tsvc::load_packet(in.f[5], i4);
    const auto cc = tsvc::load_packet(in.f[6], i4);
    tsvc::store_packet(out.f[4], i4, make_float4(aa.x + bb.x * cc.x, aa.y + bb.y * cc.y,
                                               aa.z + bb.z * cc.z, aa.w + bb.w * cc.w));
    if (i4 < m / 4) {
      const auto b = tsvc::load_packet(in.f[1], i4);
      const auto c = tsvc::load_packet(in.f[2], i4);
      const auto d = tsvc::load_packet(in.f[3], i4);
      tsvc::store_packet(out.f[0], i4,
          make_float4(b.x + c.x * d.x, b.y + c.y * d.y, b.z + c.z * d.z, b.w + c.w * d.w));
    } else if (i4 < n / 4) {
      tsvc::store_packet(out.f[0], i4, tsvc::load_packet(in.f[0], i4));
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts072_s2275_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], data.f[5], data.f[6], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts072_s2275", argc, argv);
}
