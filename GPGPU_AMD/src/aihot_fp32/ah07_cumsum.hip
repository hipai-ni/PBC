// ============================================================================
// File: app/gpu/aihot_fp32/ah07_cumsum.cu
// Description:
//     CUDA benchmark for AH07 Inclusive Prefix Sum (FP32):
//       y[i] = sum_{k=0}^{i} x[k]
//     Uses hierarchical 3-pass parallel block scan for multi-SM full tier,
//     and single-block streaming scan for upu/sm1 tiers.
//     Links directly against app/aihot_fp32/ah07_cumsum/ah07_cumsum.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void cumsum_fp32(const float* x, float* y, int n);
}

namespace {

constexpr int SCAN_THREADS = 256;
constexpr int ITEMS_PER_THREAD = 8;
constexpr int BLOCK_TILE = SCAN_THREADS * ITEMS_PER_THREAD;  // 2048

__device__ __forceinline__ float warp_inclusive_scan(float v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    float n = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= offset) v += n;
  }
  return v;
}

__device__ __forceinline__ float block_inclusive_scan(float v,
                                                      float* warp_totals) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int num_warps = SCAN_THREADS >> 5;

  float wscan = warp_inclusive_scan(v);
  if (lane == 31) warp_totals[warp_id] = wscan;
  __syncthreads();

  if (warp_id == 0) {
    float wt = (lane < num_warps) ? warp_totals[lane] : 0.0f;
    wt = warp_inclusive_scan(wt);
    if (lane < num_warps) warp_totals[lane] = wt;
  }
  __syncthreads();

  float warp_offset = (warp_id > 0) ? warp_totals[warp_id - 1] : 0.0f;
  return wscan + warp_offset;
}

// Single-block streaming scan (handles any n with 1 SM / 1 block)
__global__ void cumsum_single_block_kernel(const float* __restrict__ x,
                                           float* __restrict__ y, int n,
                                           uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float warp_totals[32];
  __shared__ float s_carry;
  if (threadIdx.x == 0) s_carry = 0.0f;
  __syncthreads();

  const int tid = threadIdx.x;
  for (int base = 0; base < n; base += BLOCK_TILE) {
    float local[ITEMS_PER_THREAD];
    float tsum = 0.0f;
    const int tbase = base + tid * ITEMS_PER_THREAD;
#pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
      int idx = tbase + k;
      float v = (idx < n) ? x[idx] : 0.0f;
      tsum += v;
      local[k] = tsum;
    }
    float bscan = block_inclusive_scan(tsum, warp_totals);
    float prefix = s_carry + (bscan - tsum);
#pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
      int idx = tbase + k;
      if (idx < n) y[idx] = prefix + local[k];
    }
    __syncthreads();
    if (tid == SCAN_THREADS - 1) s_carry += bscan;
    __syncthreads();
  }
}

// Pass 1: independent per-block inclusive scan + write block total
__global__ void cumsum_block_scan_kernel(const float* __restrict__ x,
                                         float* __restrict__ y,
                                         float* __restrict__ block_sums, int n,
                                         uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float warp_totals[32];

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int base = bid * BLOCK_TILE;
  const int tbase = base + tid * ITEMS_PER_THREAD;

  float local[ITEMS_PER_THREAD];
  float tsum = 0.0f;
#pragma unroll
  for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
    int idx = tbase + k;
    float v = (idx < n) ? x[idx] : 0.0f;
    tsum += v;
    local[k] = tsum;
  }

  float bscan = block_inclusive_scan(tsum, warp_totals);
  float excl = bscan - tsum;
#pragma unroll
  for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
    int idx = tbase + k;
    if (idx < n) y[idx] = excl + local[k];
  }
  if (tid == SCAN_THREADS - 1) block_sums[bid] = bscan;
}

// Pass 3: add exclusive block prefix offset to every block > 0
__global__ void cumsum_add_offsets_kernel(float* __restrict__ y,
                                          const float* __restrict__ block_prefix,
                                          int n, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int bid = blockIdx.x;
  if (bid == 0) return;
  const float offset = block_prefix[bid - 1];
  const int base = bid * BLOCK_TILE + threadIdx.x * ITEMS_PER_THREAD;
#pragma unroll
  for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
    int idx = base + k;
    if (idx < n) y[idx] += offset;
  }
}

// Pure in-SMEM inclusive scan (grid=1, block=256, N=2048, 16KB SMEM)
__global__ void cumsum_smem_kernel(const float* __restrict__ x,
                                   float* __restrict__ y, int reps,
                                   uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_x[BLOCK_TILE];
  alignas(16) __shared__ float s_y[BLOCK_TILE];
  __shared__ float warp_totals[32];
  const int tid = threadIdx.x;
  for (int i = tid; i < BLOCK_TILE; i += SCAN_THREADS) s_x[i] = x[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_x4 = reinterpret_cast<const float4*>(s_x);
  float4* __restrict__ s_y4 = reinterpret_cast<float4*>(s_y);

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float bias = static_cast<float>(reps - 1 - rep) * 1e-6f;
    float4 a = s_x4[tid * 2];
    float4 b = s_x4[tid * 2 + 1];
    float p0 = a.x + bias;
    float p1 = p0 + (a.y + bias);
    float p2 = p1 + (a.z + bias);
    float p3 = p2 + (a.w + bias);
    float p4 = p3 + (b.x + bias);
    float p5 = p4 + (b.y + bias);
    float p6 = p5 + (b.z + bias);
    float p7 = p6 + (b.w + bias);

    float bscan = block_inclusive_scan(p7, warp_totals);
    float excl = bscan - p7;
    s_y4[tid * 2] = make_float4(excl + p0, excl + p1, excl + p2, excl + p3);
    s_y4[tid * 2 + 1] = make_float4(excl + p4, excl + p5, excl + p6, excl + p7);
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  for (int i = tid; i < BLOCK_TILE; i += SCAN_THREADS) y[i] = s_y[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah07_cumsum\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int n = BLOCK_TILE;
    const int reps = 64;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> h_x(n), h_y(n, 0.0f);
    for (int i = 0; i < n; ++i) h_x[i] = static_cast<float>((i % 17) - 8) * 0.125f;
    float *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
    for (int i = 0; i < cli.warmup; ++i) cumsum_smem_kernel<<<1, SCAN_THREADS>>>(d_x, d_y, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      cumsum_smem_kernel<<<1, SCAN_THREADS>>>(d_x, d_y, reps, d_cyc);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      us_s.push_back(static_cast<double>(ms) * 1000.0);
      uint64_t hc = 0;
      CUDA_CHECK(cudaMemcpy(&hc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_s.push_back(static_cast<double>(hc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    std::sort(us_s.begin(), us_s.end());
    std::sort(cyc_s.begin(), cyc_s.end());
    double med_cyc = cyc_s[cyc_s.size() / 2];
    double sum_us = 0.0; for (double v : us_s) sum_us += v;
    TimingStats timing;
    timing.min_us = us_s.front();
    timing.mean_us = sum_us / static_cast<double>(us_s.size());
    timing.median_us = us_s[us_s.size() / 2];
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_s.size()));
    if (p95_idx > 0) --p95_idx;
    if (p95_idx >= us_s.size()) p95_idx = us_s.size() - 1;
    timing.p95_us = us_s[p95_idx];
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n);
    if (cli.verify) {
      std::vector<float> h_ref(n, 0.0f);
      cumsum_fp32(h_x.data(), h_ref.data(), n);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(n);
      for (int i = 0; i < n; ++i) {
        double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
        double rel = (std::fabs(h_ref[i]) > 1e-12) ? (diff / std::fabs(h_ref[i])) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= 1e-4 || rel <= 1e-4)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
    }
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah07_cumsum"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "N=2048,REPS=64(SMEM)"; rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(reps) * n; rec.flops = static_cast<double>(rec.denom_count);
    rec.bytes_moved = 2.0 * static_cast<double>(reps) * bytes; rec.grid_dim = "1";
    rec.block_dim = std::to_string(SCAN_THREADS); rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.timing = timing;
    rec.verify = vs; rec.notes = "pure in-SMEM/LDS clock64 FP32 cumsum (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "sm1") {
    n = 262144;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16777216;
  } else if (cli.tier == "custom") {
    n = 1048576;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<float> h_x(n), h_y(n, 0.0f);
  // Zero-mean periodic pattern in multiples of 0.125 -> exact FP32 partial sums
  for (int i = 0; i < n; ++i) {
    h_x[i] = static_cast<float>((i % 17) - 8) * 0.125f;
  }

  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  const int num_blocks = (n + BLOCK_TILE - 1) / BLOCK_TILE;
  const bool use_single_block = (num_blocks <= 1 || grid_cap == 1);

  float *d_x = nullptr, *d_y = nullptr, *d_bsums = nullptr, *d_bprefix = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  if (!use_single_block) {
    CUDA_CHECK(cudaMalloc(&d_bsums, static_cast<size_t>(num_blocks) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bprefix, static_cast<size_t>(num_blocks) * sizeof(float)));
  }

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
  });

  auto launch = [&](uint32_t* sm_hits) {
    if (use_single_block) {
      cumsum_single_block_kernel<<<1, SCAN_THREADS>>>(d_x, d_y, n, sm_hits);
    } else {
      cumsum_block_scan_kernel<<<num_blocks, SCAN_THREADS>>>(d_x, d_y, d_bsums, n,
                                                             sm_hits);
      cumsum_single_block_kernel<<<1, SCAN_THREADS>>>(d_bsums, d_bprefix,
                                                      num_blocks, sm_hits);
      cumsum_add_offsets_kernel<<<num_blocks, SCAN_THREADS>>>(d_y, d_bprefix, n,
                                                              sm_hits);
    }
    CUDA_CHECK(cudaGetLastError());
  };

  int active_sms = -1;
  if (!cli.ncu_mode) {
    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();
  }

  TimingStats timing;
  if (cli.ncu_mode) {
    launch(nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<float> h_ref(n, 0.0f);
    cumsum_fp32(h_x.data(), h_ref.data(), n);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    const double tol_abs = 1e-4;
    const double tol_rel = 1e-4;
    for (int i = 0; i < n; ++i) {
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

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  if (d_bsums) CUDA_CHECK(cudaFree(d_bsums));
  if (d_bprefix) CUDA_CHECK(cudaFree(d_bprefix));

  BenchRecord rec;
  rec.case_id = "ah07_cumsum";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(n);
  rec.bytes_moved = (use_single_block ? 2.0 : 4.0) * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(use_single_block ? 1 : num_blocks);
  rec.block_dim = std::to_string(SCAN_THREADS);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = use_single_block
                  ? "single-block streaming warp-scan FP32 cumsum (CUDA Core)"
                  : "3-pass hierarchical parallel block-scan FP32 cumsum (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
