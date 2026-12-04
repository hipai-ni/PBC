// ============================================================================
// File: app/gpu/aihot_fp32/ah11_rope.cu
// Description:
//     CUDA benchmark for AH11 Rotary Position Embedding (FP32):
//       y[t, 2p]   = x[t, 2p] * cos[t, p] - x[t, 2p+1] * sin[t, p]
//       y[t, 2p+1] = x[t, 2p] * sin[t, p] + x[t, 2p+1] * cos[t, p]
//     Links directly against app/aihot_fp32/ah11_rope/ah11_rope.c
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
void rope_fp32(const float* x, const float* cosv, const float* sinv, float* y,
               int n, int d);
}

namespace {

__global__ void rope_fp32_kernel(const float* __restrict__ x,
                                 const float* __restrict__ cosv,
                                 const float* __restrict__ sinv,
                                 float* __restrict__ y, int total_pairs,
                                 uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  float2* y2 = reinterpret_cast<float2*>(y);

  for (int idx = tid; idx < total_pairs; idx += stride) {
    float2 v = x2[idx];
    float c = cosv[idx];
    float s = sinv[idx];
    float2 o;
    o.x = v.x * c - v.y * s;
    o.y = v.x * s + v.y * c;
    y2[idx] = o;
  }
}

constexpr int ROPE_SMEM_N = 64;
constexpr int ROPE_SMEM_D = 48;
constexpr int ROPE_SMEM_TOTAL = ROPE_SMEM_N * ROPE_SMEM_D;        // 3072
constexpr int ROPE_SMEM_PAIRS = ROPE_SMEM_TOTAL / 2;              // 1536 (36KB total SMEM)

__global__ void rope_smem_kernel(const float* __restrict__ x,
                                 const float* __restrict__ cosv,
                                 const float* __restrict__ sinv,
                                 float* __restrict__ y, int reps,
                                 uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_x0[ROPE_SMEM_PAIRS];
  alignas(16) __shared__ float s_x1[ROPE_SMEM_PAIRS];
  alignas(16) __shared__ float s_y0[ROPE_SMEM_PAIRS];
  alignas(16) __shared__ float s_y1[ROPE_SMEM_PAIRS];
  alignas(16) __shared__ float s_cos[ROPE_SMEM_PAIRS];
  alignas(16) __shared__ float s_sin[ROPE_SMEM_PAIRS];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < ROPE_SMEM_PAIRS; i += bdim) {
    s_x0[i] = x[2 * i];
    s_x1[i] = x[2 * i + 1];
    s_cos[i] = cosv[i];
    s_sin[i] = sinv[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ x0_4 = reinterpret_cast<const float4*>(s_x0);
  const float4* __restrict__ x1_4 = reinterpret_cast<const float4*>(s_x1);
  const float4* __restrict__ c_4 = reinterpret_cast<const float4*>(s_cos);
  const float4* __restrict__ s_4 = reinterpret_cast<const float4*>(s_sin);
  float4* __restrict__ y0_4 = reinterpret_cast<float4*>(s_y0);
  float4* __restrict__ y1_4 = reinterpret_cast<float4*>(s_y1);
  constexpr int PAIRS4 = ROPE_SMEM_PAIRS >> 2;

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float bias = static_cast<float>(reps - 1 - rep) * 1e-6f;
    for (int i = tid; i < PAIRS4; i += bdim) {
      float4 vx0 = x0_4[i];
      float4 vx1 = x1_4[i];
      float4 vc = c_4[i];
      float4 vs = s_4[i];
      float4 oy0, oy1;
      float ax = vx0.x + bias; oy0.x = ax * vc.x - vx1.x * vs.x; oy1.x = ax * vs.x + vx1.x * vc.x;
      float ay = vx0.y + bias; oy0.y = ay * vc.y - vx1.y * vs.y; oy1.y = ay * vs.y + vx1.y * vc.y;
      float az = vx0.z + bias; oy0.z = az * vc.z - vx1.z * vs.z; oy1.z = az * vs.z + vx1.z * vc.z;
      float aw = vx0.w + bias; oy0.w = aw * vc.w - vx1.w * vs.w; oy1.w = aw * vs.w + vx1.w * vc.w;
      y0_4[i] = oy0;
      y1_4[i] = oy1;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  for (int i = tid; i < ROPE_SMEM_PAIRS; i += bdim) {
    y[2 * i] = s_y0[i];
    y[2 * i + 1] = s_y1[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, d_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah11_rope\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int n = ROPE_SMEM_N, d = ROPE_SMEM_D, pairs = d / 2, reps = 64;
    const size_t total = ROPE_SMEM_TOTAL, total_pairs = ROPE_SMEM_PAIRS;
    std::vector<float> h_x(total), h_cos(total_pairs), h_sin(total_pairs), h_y(total, 0.0f);
    for (size_t i = 0; i < total; ++i) h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    for (int t = 0; t < n; ++t) {
      for (int p = 0; p < pairs; ++p) {
        float angle = static_cast<float>(t) * 0.01f + static_cast<float>(p) * 0.03125f;
        h_cos[t * pairs + p] = std::cos(angle);
        h_sin[t * pairs + p] = std::sin(angle);
      }
    }
    float *d_x = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos, total_pairs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, total_pairs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    const int smem_threads = (cli.block_size > 0) ? cli.block_size : 512;
    for (int i = 0; i < cli.warmup; ++i) rope_smem_kernel<<<1, smem_threads>>>(d_x, d_cos, d_sin, d_y, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      rope_smem_kernel<<<1, smem_threads>>>(d_x, d_cos, d_sin, d_y, reps, d_cyc);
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
      rope_fp32(h_x.data(), h_cos.data(), h_sin.data(), h_ref.data(), n, d);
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
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_cos)); CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah11_rope"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "N=64,D=48,REPS=64(SMEM)"; rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(reps) * total; rec.flops = 3.0 * static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(reps) * (2.0 * total + 2.0 * total_pairs) * sizeof(float);
    rec.grid_dim = "1"; rec.block_dim = std::to_string(smem_threads); rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.timing = timing; rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 SoA FP32 RoPE (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 32, d = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 32;
    d = 32;
  } else if (cli.tier == "sm1") {
    n = 512;
    d = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 4096;
    d = 4096;
  } else if (cli.tier == "custom") {
    n = 1024;
    d = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (d_ov > 0) d = d_ov;
  if ((d & 1) != 0) {
    std::fprintf(stderr, "ah11_rope requires even d (got %d)\n", d);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int pairs = d / 2;
  const size_t total = static_cast<size_t>(n) * d;
  const size_t total_pairs = static_cast<size_t>(n) * pairs;
  std::vector<float> h_x(total), h_cos(total_pairs), h_sin(total_pairs),
      h_y(total, 0.0f);

  for (size_t i = 0; i < total; ++i) {
    h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (int t = 0; t < n; ++t) {
    for (int p = 0; p < pairs; ++p) {
      float angle = static_cast<float>(t) * 0.01f + static_cast<float>(p) * 0.03125f;
      size_t idx = static_cast<size_t>(t) * pairs + p;
      h_cos[idx] = std::cos(angle);
      h_sin[idx] = std::sin(angle);
    }
  }

  float *d_x = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cos, total_pairs * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sin, total_pairs * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), total_pairs * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), total_pairs * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  const int threads = (total_pairs <= 512) ? 128 : 256;
  int blocks = static_cast<int>((total_pairs + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    rope_fp32_kernel<<<blocks, threads>>>(d_x, d_cos, d_sin, d_y,
                                          static_cast<int>(total_pairs), sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    std::vector<float> h_ref(total, 0.0f);
    rope_fp32(h_x.data(), h_cos.data(), h_sin.data(), h_ref.data(), n, d);
    vs.mode = "full";
    vs.checked_elements = total;
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    for (size_t i = 0; i < total; ++i) {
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
  CUDA_CHECK(cudaFree(d_cos));
  CUDA_CHECK(cudaFree(d_sin));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "ah11_rope";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  // 6 FLOPs per pair = 3 FLOPs per output element
  rec.flops = 3.0 * static_cast<double>(total);
  rec.bytes_moved = (2.0 * static_cast<double>(total) +
                     2.0 * static_cast<double>(total_pairs)) *
                    sizeof(float);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "float2 pair-wise coalesced FP32 RoPE (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
