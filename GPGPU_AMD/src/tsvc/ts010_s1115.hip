// TSVC ts010_s1115 FP32 GPU benchmark. The CPU oracle is linked from ref_c/tsvc.
// Flattened matrix map with a transposed input.
#include "tsvc_benchmark.cuh"

extern "C" float ts010_s1115_fp32(float *aa, float *bb, float *cc, int m);

namespace {

struct Kernel : tsvc::Config<3, 1, 7> {
  static constexpr bool custom_smem = true;

  __device__ __forceinline__ static void element(const tsvc::Arrays<Kernel>& in,
      float (&v)[fields], int i, int n, int m) {
    float& aa = v[0];
    const float bb = v[1];
    const float* cc0 = in.f[2];
    aa = aa * cc0[(i % m) * m + i / m] + bb;
  }

  __device__ __forceinline__ static void shared_map(const tsvc::Arrays<Kernel>& in,
      const tsvc::Arrays<Kernel>& out, int reps, uint64_t* cycles) {
    constexpr int m = 32;
    alignas(16) __shared__ float a[m * m];
    alignas(16) __shared__ float b[m * m];
    alignas(16) __shared__ float result[m * m];
    __shared__ float c[m][m + 1];
    tsvc::copy_float4(a, in.f[0], m * m);
    tsvc::copy_float4(b, in.f[1], m * m);
    for (int i = threadIdx.x; i < m * m; i += blockDim.x) c[i / m][i % m] = in.f[2][i];
    __syncthreads();
    uint64_t start = 0;
    if (threadIdx.x == 0) start = clock64();
    __syncthreads();
#pragma unroll 1
    for (int rep = 0; rep < reps; ++rep) {
      for (int i4 = threadIdx.x; i4 < m * m / 4; i4 += blockDim.x) {
        const int row = i4 * 4 / m;
        const int col = i4 * 4 % m;
        const auto x = tsvc::load_packet(a, i4);
        const auto y = tsvc::load_packet(b, i4);
        tsvc::store_packet(result, i4, make_float4(
            x.x * c[col][row] + y.x, x.y * c[col + 1][row] + y.y,
            x.z * c[col + 2][row] + y.z, x.w * c[col + 3][row] + y.w));
      }
      asm volatile("" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) *cycles = clock64() - start;
    tsvc::copy_float4(out.f[0], result, m * m);
  }

  static float golden(const tsvc::Arrays<Kernel>& data, int n, int m, int& status) {
    return ts010_s1115_fp32(data.f[0], data.f[1], data.f[2], m);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return tsvc::benchmark<Kernel>("ts010_s1115", argc, argv);
}
