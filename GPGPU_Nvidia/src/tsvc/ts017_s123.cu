// TSVC ts017_s123 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Ordered variable-output packing.
#include "tsvc_benchmark.cuh"

extern "C" float ts017_s123_fp32(float *a, float *b, float *c, float *d, float *e, int n);

namespace {

struct Kernel : tsvc::Config<5, 1, 0> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    float* a = data.f[0];
    const float* b = data.f[1];
    const float* c = data.f[2];
    const float* d = data.f[3];
    const float* e = data.f[4];
    int j;

        j = -1;
        for (int i = 0; i < (n/2); i++) {
            j++;
            a[j] = b[i] + d[i] * e[i];
            if (c[i] > (float)0.) {
                j++;
                a[j] = c[i] + d[i] * e[i];
            }
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts017_s123_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], n);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts017_s123", argc, argv);
}
