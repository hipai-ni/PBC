// ============================================================================
// File: app/gpu/aihot_fp32/ah08_rmsnorm.cu
// Description:
//     CUDA benchmark for AH08 RMSNorm (FP32):
//       y[r,c] = x[r,c] * (1 / sqrt(mean(x[r,:]^2) + eps)) * gamma[c]
//     Links directly against app/aihot_fp32/ah08_rmsnorm/ah08_rmsnorm.c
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
void rmsnorm_fp32(const float* x, const float* gamma, float* y, int rows,
                  int cols, float eps);
}

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void rmsnorm_fp32_kernel(const float* __restrict__ x,
                                    const float* __restrict__ gamma,
                                    float* __restrict__ y, int rows, int cols,
                                    float eps, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  __shared__ float warp_sums[32];
  __shared__ float s_inv;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  const bool vec4 = ((cols & 3) == 0);
  const int cols4 = cols >> 2;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const float* row = x + static_cast<size_t>(r) * cols;
    float* orow = y + static_cast<size_t>(r) * cols;

    float local_sum = 0.0f;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      for (int c4 = tid; c4 < cols4; c4 += blockDim.x) {
        float4 v = row4[c4];
        local_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
    } else {
      for (int c = tid; c < cols; c += blockDim.x) {
        float v = row[c];
        local_sum += v * v;
      }
    }

    float wsum = warp_reduce_sum(local_sum);
    if (lane == 0) warp_sums[warp_id] = wsum;
    __syncthreads();

    if (warp_id == 0) {
      float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
      block_sum = warp_reduce_sum(block_sum);
      if (lane == 0) {
        float ms = block_sum / static_cast<float>(cols);
        s_inv = 1.0f / sqrtf(ms + eps);
      }
    }
    __syncthreads();

    const float inv = s_inv;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      const float4* g4 = reinterpret_cast<const float4*>(gamma);
      float4* orow4 = reinterpret_cast<float4*>(orow);
      for (int c4 = tid; c4 < cols4; c4 += blockDim.x) {
        float4 v = row4[c4];
        float4 g = g4[c4];
        float4 o;
        o.x = v.x * inv * g.x;
        o.y = v.y * inv * g.y;
        o.z = v.z * inv * g.z;
        o.w = v.w * inv * g.w;
        orow4[c4] = o;
      }
    } else {
      for (int c = tid; c < cols; c += blockDim.x) {
        orow[c] = row[c] * inv * gamma[c];
      }
    }
    __syncthreads();
  }
}

constexpr int RMS_SMEM_ROWS = 16;
constexpr int RMS_SMEM_COLS = 256;
constexpr int RMS_SMEM_TOTAL = RMS_SMEM_ROWS * RMS_SMEM_COLS;  // 4096 (33KB total SMEM)

__global__ void rmsnorm_smem_kernel(const float* __restrict__ x,
                                    const float* __restrict__ gamma,
                                    float* __restrict__ y, float eps, int reps,
                                    uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_x[RMS_SMEM_TOTAL];
  alignas(16) __shared__ float s_y[RMS_SMEM_TOTAL];
  alignas(16) __shared__ float s_g[RMS_SMEM_COLS];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;
  for (int i = tid; i < RMS_SMEM_TOTAL; i += blockDim.x) s_x[i] = x[i];
  for (int i = tid; i < RMS_SMEM_COLS; i += blockDim.x) s_g[i] = gamma[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_x4 = reinterpret_cast<const float4*>(s_x);
  const float4* __restrict__ s_g4 = reinterpret_cast<const float4*>(s_g);
  float4* __restrict__ s_y4 = reinterpret_cast<float4*>(s_y);
  constexpr int COLS4 = RMS_SMEM_COLS >> 2;  // 64 float4 per row = 2 per lane
  float4 g0 = s_g4[lane];
  float4 g1 = s_g4[lane + 32];

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps_r = eps + static_cast<float>(reps - 1 - rep) * 1e-7f;
    for (int r = warp_id; r < RMS_SMEM_ROWS; r += num_warps) {
      const int row_base = r * COLS4;
      float4 v0 = s_x4[row_base + lane];
      float4 v1 = s_x4[row_base + lane + 32];
      float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
                 v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
      float wsum = warp_reduce_sum(sq);
      float inv = __shfl_sync(0xffffffffu, rsqrtf(wsum * (1.0f / static_cast<float>(RMS_SMEM_COLS)) + eps_r), 0);
      float4 o0 = {v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w};
      float4 o1 = {v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w};
      s_y4[row_base + lane] = o0;
      s_y4[row_base + lane + 32] = o1;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  for (int i = tid; i < RMS_SMEM_TOTAL; i += blockDim.x) y[i] = s_y[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int rows_ov = -1, cols_ov = -1;
  float eps = 1e-6f;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_ov = std::atoi(argv[++i]);
    } else if (arg == "--cols" && i + 1 < argc) {
      cols_ov = std::atoi(argv[++i]);
    } else if (arg == "--eps" && i + 1 < argc) {
      eps = std::strtof(argv[++i], nullptr);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for ah08_rmsnorm (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int rows = RMS_SMEM_ROWS, cols = RMS_SMEM_COLS, reps = 64;
    const size_t total = RMS_SMEM_TOTAL;
    std::vector<float> h_x(total), h_g(cols), h_y(total, 0.0f);
    for (size_t i = 0; i < total; ++i) h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    for (int i = 0; i < cols; ++i) h_g[i] = 1.0f + static_cast<float>(i % 5) * 0.125f;
    float *d_x = nullptr, *d_g = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
    const int smem_threads = (cli.block_size > 0) ? cli.block_size : 512;
    for (int i = 0; i < cli.warmup; ++i) rmsnorm_smem_kernel<<<1, smem_threads>>>(d_x, d_g, d_y, eps, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      rmsnorm_smem_kernel<<<1, smem_threads>>>(d_x, d_g, d_y, eps, reps, d_cyc);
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost));
    VerifyStats vs; vs.total_elements = total;
    if (cli.verify) {
      std::vector<float> h_ref(total, 0.0f);
      rmsnorm_fp32(h_x.data(), h_g.data(), h_ref.data(), rows, cols, eps);
      vs.mode = "full"; vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
        double rel = (std::fabs(h_ref[i]) > 1e-12) ? (diff / std::fabs(h_ref[i])) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= 1e-4 || rel <= 1e-4)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else vs.passed = true;
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah08_rmsnorm"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "rows=16,cols=256,REPS=64(SMEM)"; rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(reps) * total; rec.flops = 4.0 * static_cast<double>(rec.denom_count);
    rec.bytes_moved = 2.0 * static_cast<double>(rec.denom_count) * sizeof(float); rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads); rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.timing = timing; rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 FP32 RMSNorm (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int rows = 32, cols = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    rows = 32;
    cols = 32;
  } else if (cli.tier == "sm1") {
    rows = 512;
    cols = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    rows = 4096;
    cols = 4096;
  } else if (cli.tier == "custom") {
    rows = 1024;
    cols = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (rows_ov > 0) rows = rows_ov;
  if (cols_ov > 0) cols = cols_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(rows) * cols;
  std::vector<float> h_x(total), h_gamma(cols), h_y(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (int i = 0; i < cols; ++i) {
    h_gamma[i] = 1.0f + static_cast<float>(i % 5) * 0.125f;
  }

  float *d_x = nullptr, *d_gamma = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gamma, static_cast<size_t>(cols) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(
        cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(),
                          static_cast<size_t>(cols) * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  int threads = 256;
  if (cols <= 32) {
    threads = 32;
  } else if (cols <= 128) {
    threads = 128;
  }
  int blocks = rows;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    rmsnorm_fp32_kernel<<<blocks, threads>>>(d_x, d_gamma, d_y, rows, cols, eps,
                                             sm_hits);
    CUDA_CHECK(cudaGetLastError());
  };

  SmProbeBuffer sm_probe;
  sm_probe.init(dev.total_sms);
  launch(sm_probe.d_hits);
  CUDA_CHECK(cudaDeviceSynchronize());
  int active_sms = sm_probe.count_active_sms(dev.total_sms);
  sm_probe.destroy();

  TimingStats timing =
      measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(
        cudaMemcpy(h_y.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    if (total <= (1ULL << 24)) {
      std::vector<float> h_ref(total, 0.0f);
      rmsnorm_fp32(h_x.data(), h_gamma.data(), h_ref.data(), rows, cols, eps);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double diff =
            std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
        double denom = std::fabs(static_cast<double>(h_ref[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      const int sample_rows = (rows < 64) ? rows : 64;
      std::vector<float> ref_row(cols, 0.0f);
      vs.mode = "sampled_rows";
      vs.checked_elements = static_cast<size_t>(sample_rows) * cols;
      for (int s = 0; s < sample_rows; ++s) {
        int r = (sample_rows == 1) ? 0 : (s * (rows - 1)) / (sample_rows - 1);
        rmsnorm_fp32(h_x.data() + static_cast<size_t>(r) * cols, h_gamma.data(),
                     ref_row.data(), 1, cols, eps);
        const float* got = h_y.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
          double diff = std::fabs(static_cast<double>(got[c]) -
                                  static_cast<double>(ref_row[c]));
          double denom = std::fabs(static_cast<double>(ref_row[c]));
          double rel = (denom > 1e-12) ? (diff / denom) : diff;
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          if (rel > vs.max_rel_err) vs.max_rel_err = rel;
          if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    }
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_gamma));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "ah08_rmsnorm";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "rows=" + std::to_string(rows) + ",cols=" + std::to_string(cols);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  // Per element: x*x + add + x*inv*gamma (~4 FLOPs) + 1 rsqrt per row.
  rec.flops = 4.0 * static_cast<double>(total) + 4.0 * static_cast<double>(rows);
  rec.bytes_moved =
      (2.0 * static_cast<double>(total) + static_cast<double>(cols)) *
      sizeof(float);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "warp-shuffle + block-reduce FP32 CUDA Core + SFU sqrt";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
