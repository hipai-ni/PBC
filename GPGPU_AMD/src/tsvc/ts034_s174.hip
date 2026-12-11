// TSVC ts034_s174 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts034_s174_fp32(float *a, float *b, int half_n, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const int half_packets = n / 8;
    if (i4 < half_packets) {
      tsvc::store_packet(out.f[0], i4, tsvc::load_packet(in.f[0], i4));
    } else {
      const auto a = tsvc::load_packet(in.f[0], i4 - half_packets);
      const auto b = tsvc::load_packet(in.f[1], i4 - half_packets);
      tsvc::store_packet(out.f[0], i4, make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w));
    }
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts034_s174_fp32(data.f[0], data.f[1], n / 2, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts034_s174", argc, argv);
}
