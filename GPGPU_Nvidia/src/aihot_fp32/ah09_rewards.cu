// ============================================================================
// File: app/gpu/aihot_fp32/ah09_rewards.cu
// Description:
//     CUDA benchmark for AH09 GRPO Group Rewards Normalization (FP32):
//       rewards[b, i] = (scores[b, i] - mean_b) / sqrt(var_b + eps)
//     Links directly against app/aihot_fp32/ah09_rewards/ah09_rewards.c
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
void rewards_fp32(const float* scores, float* rewards, int g, float eps);
}

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void rewards_fp32_kernel(const float* __restrict__ scores,
                                    float* __restrict__ rewards, int groups,
                                    int g, float eps, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  __shared__ float warp_sums[32];
  __shared__ float s_mean;
  __shared__ float s_inv_std;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  const bool vec4 = ((g & 3) == 0);
  const int g4 = g >> 2;

  for (int b = blockIdx.x; b < groups; b += gridDim.x) {
    const float* row = scores + static_cast<size_t>(b) * g;
    float* orow = rewards + static_cast<size_t>(b) * g;

    // Pass 1: mean
    float local_sum = 0.0f;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      for (int c4 = tid; c4 < g4; c4 += blockDim.x) {
        float4 v = row4[c4];
        local_sum += (v.x + v.y) + (v.z + v.w);
      }
    } else {
      for (int c = tid; c < g; c += blockDim.x) {
        local_sum += row[c];
      }
    }
    float wsum = warp_reduce_sum(local_sum);
    if (lane == 0) warp_sums[warp_id] = wsum;
    __syncthreads();
    if (warp_id == 0) {
      float bsum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
      bsum = warp_reduce_sum(bsum);
      if (lane == 0) s_mean = bsum / static_cast<float>(g);
    }
    __syncthreads();

    // Pass 2: variance
    const float mean = s_mean;
    float local_var = 0.0f;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      for (int c4 = tid; c4 < g4; c4 += blockDim.x) {
        float4 v = row4[c4];
        float d0 = v.x - mean;
        float d1 = v.y - mean;
        float d2 = v.z - mean;
        float d3 = v.w - mean;
        local_var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      }
    } else {
      for (int c = tid; c < g; c += blockDim.x) {
        float d = row[c] - mean;
        local_var += d * d;
      }
    }
    float wvar = warp_reduce_sum(local_var);
    if (lane == 0) warp_sums[warp_id] = wvar;
    __syncthreads();
    if (warp_id == 0) {
      float bvar = (lane < num_warps) ? warp_sums[lane] : 0.0f;
      bvar = warp_reduce_sum(bvar);
      if (lane == 0) s_inv_std = 1.0f / sqrtf(bvar / static_cast<float>(g) + eps);
    }
    __syncthreads();

    // Pass 3: normalize
    const float inv_std = s_inv_std;
    if (vec4) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      float4* orow4 = reinterpret_cast<float4*>(orow);
      for (int c4 = tid; c4 < g4; c4 += blockDim.x) {
        float4 v = row4[c4];
        float4 o;
        o.x = (v.x - mean) * inv_std;
        o.y = (v.y - mean) * inv_std;
        o.z = (v.z - mean) * inv_std;
        o.w = (v.w - mean) * inv_std;
        orow4[c4] = o;
      }
    } else {
      for (int c = tid; c < g; c += blockDim.x) {
        orow[c] = (row[c] - mean) * inv_std;
      }
    }
    __syncthreads();
  }
}

constexpr int REW_SMEM_GROUPS = 16;
constexpr int REW_SMEM_G = 256;
constexpr int REW_SMEM_TOTAL = REW_SMEM_GROUPS * REW_SMEM_G;  // 4096 (32KB SMEM)

__global__ void rewards_smem_kernel(const float* __restrict__ scores,
                                    float* __restrict__ rewards, float eps,
                                    int reps, uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_in[REW_SMEM_TOTAL];
  alignas(16) __shared__ float s_out[REW_SMEM_TOTAL];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;
  for (int i = tid; i < REW_SMEM_TOTAL; i += blockDim.x) s_in[i] = scores[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_in4 = reinterpret_cast<const float4*>(s_in);
  float4* __restrict__ s_out4 = reinterpret_cast<float4*>(s_out);
  constexpr int G4 = REW_SMEM_G >> 2;  // 64 float4 per group = 2 per lane
  constexpr float INV_G = 1.0f / static_cast<float>(REW_SMEM_G);

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps_r = eps + static_cast<float>(reps - 1 - rep) * 1e-8f;
    for (int b = warp_id; b < REW_SMEM_GROUPS; b += num_warps) {
      const int row_base = b * G4;
      float4 v0 = s_in4[row_base + lane];
      float4 v1 = s_in4[row_base + lane + 32];
      float lsum = (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
      float mean = __shfl_sync(0xffffffffu, warp_reduce_sum(lsum) * INV_G, 0);

      float d0x = v0.x - mean, d0y = v0.y - mean, d0z = v0.z - mean, d0w = v0.w - mean;
      float d1x = v1.x - mean, d1y = v1.y - mean, d1z = v1.z - mean, d1w = v1.w - mean;
      float lvar = d0x * d0x + d0y * d0y + d0z * d0z + d0w * d0w +
                   d1x * d1x + d1y * d1y + d1z * d1z + d1w * d1w;
      float inv_std = __shfl_sync(0xffffffffu, rsqrtf(warp_reduce_sum(lvar) * INV_G + eps_r), 0);

      float4 o0 = {d0x * inv_std, d0y * inv_std, d0z * inv_std, d0w * inv_std};
      float4 o1 = {d1x * inv_std, d1y * inv_std, d1z * inv_std, d1w * inv_std};
      s_out4[row_base + lane] = o0;
      s_out4[row_base + lane + 32] = o1;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  for (int i = tid; i < REW_SMEM_TOTAL; i += blockDim.x) rewards[i] = s_out[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int groups_ov = -1, g_ov = -1;
  float eps = 1e-8f;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--groups" && i + 1 < argc) {
      groups_ov = std::atoi(argv[++i]);
    } else if (arg == "--g" && i + 1 < argc) {
      g_ov = std::atoi(argv[++i]);
    } else if (arg == "--eps" && i + 1 < argc) {
      eps = std::strtof(argv[++i], nullptr);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah09_rewards\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int groups = REW_SMEM_GROUPS, g = REW_SMEM_G, reps = 64;
    const size_t total = REW_SMEM_TOTAL;
    const size_t bytes = total * sizeof(float);
    std::vector<float> h_s(total), h_r(total, 0.0f);
    for (size_t i = 0; i < total; ++i) {
      h_s[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f +
               static_cast<float>((i / static_cast<size_t>(g)) % 7) * 0.05f;
    }
    float *d_s = nullptr, *d_r = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, bytes));
    CUDA_CHECK(cudaMalloc(&d_r, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), bytes, cudaMemcpyHostToDevice));
    const int smem_threads = (cli.block_size > 0) ? cli.block_size : 512;
    for (int i = 0; i < cli.warmup; ++i) rewards_smem_kernel<<<1, smem_threads>>>(d_s, d_r, eps, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      rewards_smem_kernel<<<1, smem_threads>>>(d_s, d_r, eps, reps, d_cyc);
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
    CUDA_CHECK(cudaMemcpy(h_r.data(), d_r, bytes, cudaMemcpyDeviceToHost));
    VerifyStats vs; vs.total_elements = total;
    if (cli.verify) {
      std::vector<float> ref_row(g, 0.0f);
      vs.mode = "full"; vs.checked_elements = total;
      for (int b = 0; b < groups; ++b) {
        rewards_fp32(h_s.data() + b * g, ref_row.data(), g, eps);
        for (int c = 0; c < g; ++c) {
          double diff = std::fabs(static_cast<double>(h_r[b * g + c]) - static_cast<double>(ref_row[c]));
          double rel = (std::fabs(ref_row[c]) > 1e-12) ? (diff / std::fabs(ref_row[c])) : diff;
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          if (rel > vs.max_rel_err) vs.max_rel_err = rel;
          if (!(diff <= 1e-4 || rel <= 1e-4)) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else vs.passed = true;
    CUDA_CHECK(cudaFree(d_s)); CUDA_CHECK(cudaFree(d_r)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah09_rewards"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "groups=16,g=256,REPS=64(SMEM)"; rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(reps) * total; rec.flops = 6.0 * static_cast<double>(rec.denom_count);
    rec.bytes_moved = 2.0 * static_cast<double>(reps) * bytes; rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads); rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.timing = timing; rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 FP32 GRPO rewards (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int groups = 1, g = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    groups = 1;
    g = 64;
  } else if (cli.tier == "sm1") {
    groups = 512;
    g = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    groups = 16384;
    g = 1024;
  } else if (cli.tier == "custom") {
    groups = 1024;
    g = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (groups_ov > 0) groups = groups_ov;
  if (g_ov > 0) g = g_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(groups) * g;
  const size_t bytes = total * sizeof(float);
  std::vector<float> h_scores(total), h_rewards(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    h_scores[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f +
                  static_cast<float>((i / static_cast<size_t>(g)) % 7) * 0.05f;
  }

  float *d_scores = nullptr, *d_rewards = nullptr;
  CUDA_CHECK(cudaMalloc(&d_scores, bytes));
  CUDA_CHECK(cudaMalloc(&d_rewards, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), bytes, cudaMemcpyHostToDevice));
  });

  int threads = 256;
  if (g <= 64) {
    threads = 32;
  } else if (g <= 256) {
    threads = 64;
  }
  int blocks = groups;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    rewards_fp32_kernel<<<blocks, threads>>>(d_scores, d_rewards, groups, g, eps,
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
    CUDA_CHECK(cudaMemcpy(h_rewards.data(), d_rewards, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    const int sample_groups = (groups <= 256) ? groups : 128;
    std::vector<float> ref_row(g, 0.0f);
    vs.mode = (sample_groups == groups) ? "full" : "sampled_groups";
    vs.checked_elements = static_cast<size_t>(sample_groups) * g;
    for (int s = 0; s < sample_groups; ++s) {
      int b = (sample_groups == 1) ? 0 : (s * (groups - 1)) / (sample_groups - 1);
      rewards_fp32(h_scores.data() + static_cast<size_t>(b) * g, ref_row.data(), g, eps);
      const float* got = h_rewards.data() + static_cast<size_t>(b) * g;
      for (int c = 0; c < g; ++c) {
        double diff = std::fabs(static_cast<double>(got[c]) - static_cast<double>(ref_row[c]));
        double denom = std::fabs(static_cast<double>(ref_row[c]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_scores));
  CUDA_CHECK(cudaFree(d_rewards));

  BenchRecord rec;
  rec.case_id = "ah09_rewards";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "groups=" + std::to_string(groups) + ",g=" + std::to_string(g);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 6.0 * static_cast<double>(total) + 6.0 * static_cast<double>(groups);
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "warp-shuffle multi-group FP32 GRPO rewards norm (CUDA Core + SFU sqrt)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
