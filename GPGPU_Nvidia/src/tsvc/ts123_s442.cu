// TSVC ts123_s442 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
#include "tsvc_benchmark.cuh"

extern "C" float ts123_s442_fp32(float *a, float *b, float *c, float *d, float *e, const int *indx, int n);

namespace {

struct Kernel : tsvc::Config<5, 1, 0> {
  static constexpr bool indices = true;
  static int index(int i, int n, int m) {
    return i % 4 + 1;
  }

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& a = v[0];
    const float b = v[1];
    const float c = v[2];
    const float d = v[3];
    const float e = v[4];
    const int* ip = in.index;
    float x;
    switch (ip[i]) {
      case 2: x = c; break;
      case 3: x = d; break;
      case 4: x = e; break;
      default: x = b; break;
    }
    a += x * x;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts123_s442_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], data.index, n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts123_s442", argc, argv);
}
