// TSVC ts122_s441 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts122_s441_fp32(float *a, float *b, float *c, float *d, int n);

namespace {

struct Kernel : tsvc::Config<4, 1, 0> {
  static float initialize(int slot, int i, int n, int m, float value) {
    return slot == 3 && i % 5 == 0 ? 0.0f : value;
  }

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float c = v[2];
    const float d = v[3];
    if (d < 0.0f) a += b * c;
    else if (d == 0.0f) a += b * b;
    else a += c * c;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts122_s441_fp32(data.f[0], data.f[1], data.f[2], data.f[3], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts122_s441", argc, argv);
}
