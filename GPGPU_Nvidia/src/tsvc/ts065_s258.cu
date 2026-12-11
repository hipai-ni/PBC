// TSVC ts065_s258 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Sequential carry propagates between positive predicates.
#include "tsvc_benchmark.cuh"

extern "C" float ts065_s258_fp32(float *a, float *b, float *c, float *d, float *e, float *aa, int n, int m);

namespace {

struct Kernel : tsvc::Config<6, 18, 32> {
  static constexpr tsvc::Path path = tsvc::Path::batch;

  __device__ __forceinline__ static float ordered(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    const float* a = data.f[0];
    float* b = data.f[1];
    const float* c = data.f[2];
    const float* d = data.f[3];
    float* e = data.f[4];
    const float* aa = data.f[5];
    (void)n;
    float s;

        s = 0.;
        for (int i = 0; i < m; ++i) {
            if (a[i] > 0.) {
                s = d[i] * d[i];
            }
            b[i] = s * c[i] + d[i];
            e[i] = (s + (float)1.) * aa[(0) * m + (i)];
        }
    return 0.0f;
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts065_s258_fp32(data.f[0], data.f[1], data.f[2], data.f[3], data.f[4], data.f[5], n, m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts065_s258", argc, argv);
}
