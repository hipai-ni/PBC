// ============================================================================
// File: tsvc_common.cuh
// Description:
//     Shared helpers for TSVC FP32 GPU benchmarks (CUDA & HIP portable).
//     Provides deterministic input initialization matching Clean FP32 C refs,
//     FP32 tolerance verification, SMEM clock64() measurement, and portable
//     wave32 ballot/shuffle primitives.
// ============================================================================

#ifndef SWD_TSVC_COMMON_CUH
#define SWD_TSVC_COMMON_CUH

#include "../gpu_bench.cuh"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#ifndef cudaMemcpyDeviceToDevice
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

__device__ __forceinline__ uint32_t tsvc_ballot32(int pred) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return static_cast<uint32_t>(__ballot(pred));
#else
  return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ float tsvc_warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float tsvc_warp_max(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    float o = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ float tsvc_warp_min(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    float o = __shfl_down_sync(0xFFFFFFFFu, v, offset);
    if (o < v) v = o;
  }
  return v;
}

__device__ __forceinline__ float tsvc_warp_prod(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v *= __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

inline void tsvc_init_1d(std::vector<float>& arr, int mul, int off) {
  const int n = static_cast<int>(arr.size());
  for (int i = 0; i < n; ++i) {
    arr[i] = static_cast<float>(((i * mul + off) % 17) - 8) * 0.25f + 0.125f;
  }
}

inline void tsvc_init_2d(std::vector<float>& arr, int mul, int off) {
  const int n = static_cast<int>(arr.size());
  for (int i = 0; i < n; ++i) {
    arr[i] = static_cast<float>(((i * mul + off) % 19) - 9) * 0.25f + 0.125f;
  }
}

inline VerifyStats tsvc_verify_fp32(const float* got, const float* ref,
                                    size_t count, double atol = 1e-4,
                                    double rtol = 1e-4) {
  VerifyStats vs;
  vs.mode = "fp32_tol";
  vs.total_elements = count;
  vs.checked_elements = count;
  vs.mismatch_count = 0;
  vs.max_abs_err = 0.0;
  vs.max_rel_err = 0.0;
  for (size_t i = 0; i < count; ++i) {
    double g = static_cast<double>(got[i]);
    double r = static_cast<double>(ref[i]);
    if (std::isnan(g) || std::isnan(r) || std::isinf(g) || std::isinf(r)) {
      vs.mismatch_count++;
      continue;
    }
    double abs_e = std::fabs(g - r);
    double rel_e = abs_e / std::max(1e-12, std::fabs(r));
    if (abs_e > vs.max_abs_err) vs.max_abs_err = abs_e;
    if (rel_e > vs.max_rel_err) vs.max_rel_err = rel_e;
    if (abs_e > atol + rtol * std::fabs(r)) {
      vs.mismatch_count++;
    }
  }
  vs.passed = (vs.mismatch_count == 0);
  return vs;
}

template <typename Fn>
inline TimingStats tsvc_measure_smem(Fn&& launch_fn, uint64_t* d_cyc,
                                     int warmup, int iters,
                                     double& out_hw_cycles) {
  for (int w = 0; w < warmup; ++w) {
    launch_fn();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  const int runs = (iters > 0) ? iters : 1;
  std::vector<double> us_samples;
  std::vector<double> cyc_samples;
  us_samples.reserve(runs);
  cyc_samples.reserve(runs);

  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  for (int it = 0; it < runs; ++it) {
    CUDA_CHECK(cudaEventRecord(ev_start));
    launch_fn();
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    us_samples.push_back(static_cast<double>(ms) * 1000.0);

    uint64_t h_cyc = 0;
    CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    cyc_samples.push_back(static_cast<double>(h_cyc));
  }

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));

  std::sort(us_samples.begin(), us_samples.end());
  std::sort(cyc_samples.begin(), cyc_samples.end());
  double sum_us = 0.0;
  for (double v : us_samples) sum_us += v;
  size_t mid = us_samples.size() / 2;

  TimingStats st;
  st.min_us = us_samples.front();
  st.mean_us = sum_us / static_cast<double>(us_samples.size());
  st.median_us = (us_samples.size() % 2 == 1)
                     ? us_samples[mid]
                     : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
  size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
  if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
  st.p95_us = us_samples[p95_idx];

  out_hw_cycles = (cyc_samples.size() % 2 == 1)
                      ? cyc_samples[mid]
                      : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);
  return st;
}

#endif  // SWD_TSVC_COMMON_CUH
