// TSVC ts024_s132 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Updates only the first row while preserving the full matrix output.
#include "tsvc_benchmark.cuh"

extern "C" float ts024_s132_fp32(float *b, float *c, float *aa, int n, int m);

namespace {

struct Kernel : tsvc::Config<3, 4, 4> {
  static constexpr bool custom_packet = true;

  __device__ __forceinline__ static void packet(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int i4, int n, int m) {
    auto aa = tsvc::load_packet(in.f[2], i4);
    const int col = 4 * i4;
    if (col < m) {
      const auto b = tsvc::load_packet(in.f[0], i4);
      const float c = in.f[1][1];
      const float* row = in.f[2] + m + col;
      if (col > 0) aa.x = row[-1] + b.x * c;
      aa.y = row[0] + b.y * c;
      aa.z = row[1] + b.z * c;
      aa.w = row[2] + b.w * c;
    }
    tsvc::store_packet(out.f[2], i4, aa);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts024_s132_fp32(data.f[0], data.f[1], data.f[2], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts024_s132", argc, argv);
}
