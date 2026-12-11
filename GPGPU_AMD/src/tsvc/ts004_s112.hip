// TSVC ts004_s112 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// The descending C loop reads the original left neighbor.
#include "tsvc_benchmark.cuh"

extern "C" float ts004_s112_fp32(float *a, float *b, int n);

namespace {

struct Kernel : tsvc::Config<2, 1, 0> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    const auto a = tsvc::load_packet(in.f[0], i4);
    const auto b = tsvc::load_packet(in.f[1], i4);
    const int base = 4 * i4;
    const float head = base ? in.f[0][base - 1] + in.f[1][base - 1] : a.x;
    tsvc::store_packet(out.f[0], i4, make_float4(head, a.x + b.x, a.y + b.y, a.z + b.z));
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts004_s112_fp32(data.f[0], data.f[1], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts004_s112", argc, argv);
}
