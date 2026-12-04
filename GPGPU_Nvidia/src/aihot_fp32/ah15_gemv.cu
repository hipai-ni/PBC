// ============================================================================
// File: app/gpu/aihot_fp32/ah15_gemv.cu
// Description:
//     CUDA benchmark for AH15 GEMV (FP32): y[m] = A[m, k] * x[k].
//     Tracks:
//       - cuda_core   : hand-written warp-per-row float4 coalesced FP32 GEMV
//       - cublas_fp32 : cuBLAS SGEMV with CUBLAS_PEDANTIC_MATH (TC disabled)
//     Links directly against app/aihot_fp32/ah15_gemv/ah15_gemv.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void gemv_fp32(const float* A, const float* x, float* y, int m, int k);
}

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t _st = (call);                                             \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                      \
      std::fprintf(stderr, "cuBLAS error at %s:%d code=%d\n", __FILE__,      \
                   __LINE__, static_cast<int>(_st));                         \
      std::exit(2);                                                          \
    }                                                                        \
  } while (0)

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Each warp computes one output row y[r] = dot(A[r,:], x[:])
__global__ void gemv_fp32_kernel(const float* __restrict__ A,
                                 const float* __restrict__ x,
                                 float* __restrict__ y, int m, int k,
                                 uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int warps_per_block = blockDim.x >> 5;
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
  const int total_warps = gridDim.x * warps_per_block;

  const bool vec4 = ((k & 3) == 0);
  const int k4 = k >> 2;

  for (int r = global_warp; r < m; r += total_warps) {
    const float* row = A + static_cast<size_t>(r) * k;
    float sum = 0.0f;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      const float4* x4 = reinterpret_cast<const float4*>(x);
      for (int c4 = lane; c4 < k4; c4 += 32) {
        float4 a = row4[c4];
        float4 b = x4[c4];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
    } else {
      for (int c = lane; c < k; c += 32) {
        sum += row[c] * x[c];
      }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[r] = sum;
  }
}

constexpr int SMEM_M = 128;
constexpr int SMEM_K = 64;
constexpr int SMEM_A_ELEMS = SMEM_M * SMEM_K;  // 8192 floats = 32 KB
constexpr int SMEM_THREADS = 512;              // 16 warps
constexpr int SMEM_REPS = 64;

__global__ void gemv_fp32_smem_kernel(const float* __restrict__ A,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_A[SMEM_A_ELEMS];
  alignas(16) __shared__ float s_x[SMEM_K];
  __shared__ float s_y[SMEM_M];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  constexpr int warps_per_block = SMEM_THREADS >> 5;  // 16

  for (int i = tid; i < SMEM_A_ELEMS; i += SMEM_THREADS) {
    s_A[i] = A[i];
  }
  if (tid < SMEM_K) {
    s_x[tid] = x[tid];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float2* __restrict__ s_A2 = reinterpret_cast<const float2*>(s_A);
  const float2* __restrict__ s_x2 = reinterpret_cast<const float2*>(s_x);
  const float2 xv = s_x2[lane];  // 32 lanes x float2 = 64 floats (entire x in regs)

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float bias = static_cast<float>(reps - 1 - rep) * 1e-6f;
#pragma unroll
    for (int r = warp_id; r < SMEM_M; r += warps_per_block) {
      float2 av = s_A2[r * 32 + lane];
      float sum = (lane == 0) ? bias : 0.0f;
      sum = fmaf(av.x, xv.x, sum);
      sum = fmaf(av.y, xv.y, sum);
      sum = warp_reduce_sum(sum);
      if (lane == 0) s_y[r] = sum;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  if (tid < SMEM_M) {
    y[tid] = s_y[tid];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int m_ov = -1, k_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m_ov = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32") {
    std::fprintf(stderr, "Unsupported --impl %s for ah15_gemv\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int m = SMEM_M;
    constexpr int k = SMEM_K;
    constexpr size_t a_elems = static_cast<size_t>(SMEM_A_ELEMS);

    std::vector<float> h_A(a_elems), h_x(k), h_y(m, 0.0f);
    for (size_t i = 0; i < a_elems; ++i) {
      h_A[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }
    for (int i = 0; i < k; ++i) {
      h_x[i] = static_cast<float>((i % 7) - 3) * 0.125f;
    }

    float *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, a_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(k) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(m) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), a_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(),
                            static_cast<size_t>(k) * sizeof(float),
                            cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      gemv_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_A, d_x, d_y, SMEM_REPS,
                                                 d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) launch_smem();
    CUDA_CHECK(cudaDeviceSynchronize());

    const int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_samples;
    std::vector<double> cyc_samples;
    us_samples.reserve(runs);
    cyc_samples.reserve(runs);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int it = 0; it < runs; ++it) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      launch_smem();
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
    auto calc_median = [](const std::vector<double>& v) -> double {
      size_t mid = v.size() / 2;
      return (v.size() % 2 == 1) ? v[mid] : (0.5 * (v[mid - 1] + v[mid]));
    };

    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = calc_median(us_samples);
    size_t p95_idx =
        static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y,
                            static_cast<size_t>(m) * sizeof(float),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(m);
    if (cli.verify) {
      std::vector<float> h_ref(m, 0.0f);
      gemv_fp32(h_A.data(), h_x.data(), h_ref.data(), m, k);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(m);
      const double tol_abs = 1e-4;
      const double tol_rel = 1e-4;
      for (int i = 0; i < m; ++i) {
        double diff = std::fabs(static_cast<double>(h_y[i]) -
                                static_cast<double>(h_ref[i]));
        double denom = std::fabs(static_cast<double>(h_ref[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah15_gemv";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "M=" + std::to_string(m) + ",K=" + std::to_string(k) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "product";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * a_elems;
    rec.flops = 2.0 * static_cast<double>(SMEM_REPS) * static_cast<double>(a_elems);
    rec.bytes_moved =
        static_cast<double>(SMEM_REPS) *
        (static_cast<double>(a_elems) + static_cast<double>(k) +
         static_cast<double>(m)) *
        sizeof(float);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS warp-per-row FP32 GEMV (M=128,K=64, 32.75KB SMEM, grid=1, block=512, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int m = 16, k = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    m = 16;
    k = 16;
  } else if (cli.tier == "sm1") {
    m = 512;
    k = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    m = 4096;
    k = 4096;
  } else if (cli.tier == "custom") {
    m = 1024;
    k = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_ov > 0) m = m_ov;
  if (k_ov > 0) k = k_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t a_elems = static_cast<size_t>(m) * k;
  std::vector<float> h_A(a_elems), h_x(k), h_y(m, 0.0f);
  for (size_t i = 0; i < a_elems; ++i) {
    h_A[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (int i = 0; i < k; ++i) {
    h_x[i] = static_cast<float>((i % 7) - 3) * 0.125f;
  }

  float *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, a_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(k) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(m) * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), a_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(k) * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  int active_sms = -1;
  std::string grid_str = "lib";
  std::string block_str = "lib";
  TimingStats timing;
  std::string notes;

  if (cli.impl == "cuda_core") {
    const int threads = 256;  // 8 warps per block
    const int warps_per_block = threads >> 5;
    int blocks = (m + warps_per_block - 1) / warps_per_block;
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
    grid_str = std::to_string(blocks);
    block_str = std::to_string(threads);

    auto launch = [&](uint32_t* sm_hits) {
      gemv_fp32_kernel<<<blocks, threads>>>(d_A, d_x, d_y, m, k, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    };
    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();

    timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
    notes = "warp-per-row float4 coalesced FP32 GEMV (CUDA Core)";
  } else {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    // Row-major A[m, k] is column-major A^T[k, m]; y = (A^T)^T * x
    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
      CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_T, k, m, &alpha, d_A, k, d_x, 1,
                               &beta, d_y, 1));
    };
    timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    CUBLAS_CHECK(cublasDestroy(handle));
    notes = "cuBLAS SGEMV with CUBLAS_PEDANTIC_MATH (TC disabled)";
  }

  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, static_cast<size_t>(m) * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(m);
  if (cli.verify) {
    std::vector<float> h_ref(m, 0.0f);
    gemv_fp32(h_A.data(), h_x.data(), h_ref.data(), m, k);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(m);
    const double tol_abs = 1e-4;
    const double tol_rel = 1e-4;
    for (int i = 0; i < m; ++i) {
      double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
      double denom = std::fabs(static_cast<double>(h_ref[i]));
      double rel = (denom > 1e-12) ? (diff / denom) : diff;
      if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      if (rel > vs.max_rel_err) vs.max_rel_err = rel;
      if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "ah15_gemv";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "M=" + std::to_string(m) + ",K=" + std::to_string(k);
  rec.denom_type = "product";
  rec.denom_count = static_cast<uint64_t>(a_elems);
  rec.flops = 2.0 * static_cast<double>(a_elems);
  rec.bytes_moved = (static_cast<double>(a_elems) + static_cast<double>(k) +
                     static_cast<double>(m)) *
                    sizeof(float);
  rec.grid_dim = grid_str;
  rec.block_dim = block_str;
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = notes;

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
