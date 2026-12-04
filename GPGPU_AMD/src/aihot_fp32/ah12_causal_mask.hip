// ============================================================================
// File: app/gpu/aihot_fp32/ah12_causal_mask.cu
// Description:
//     CUDA benchmark for AH12 Causal Mask (FP32):
//       in-place s[i, j] = -INFINITY for j > i.
//     Links directly against app/aihot_fp32/ah12_causal_mask/ah12_causal_mask.c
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
void causal_mask(float* s, int n);
}

namespace {

__global__ void causal_mask_kernel(float* __restrict__ s, int n,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const float neg_inf = -INFINITY;
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    float* row = s + static_cast<size_t>(i) * n;
    for (int j = i + 1 + threadIdx.x; j < n; j += blockDim.x) {
      row[j] = neg_inf;
    }
  }
}

constexpr int SMEM_N = 64;
constexpr int SMEM_TOTAL = SMEM_N * SMEM_N;  // 4096 floats = 16 KB
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void causal_mask_smem_kernel(float* __restrict__ s, int reps,
                                        uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_buf[SMEM_TOTAL];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int idx = tid; idx < SMEM_TOTAL; idx += bdim) {
    s_buf[idx] = s[idx];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  float4* __restrict__ s_buf4 = reinterpret_cast<float4*>(s_buf);
  constexpr int TOTAL4 = SMEM_TOTAL >> 2;  // 1024 float4

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float fill_val =
        (r == reps - 1) ? -INFINITY : -static_cast<float>(r + 1);
    const float4 fill4 = make_float4(fill_val, fill_val, fill_val, fill_val);
    for (int idx4 = tid; idx4 < TOTAL4; idx4 += bdim) {
      const int row = idx4 >> 4;         // / 16 (64 cols = 16 float4)
      const int col0 = (idx4 & 15) << 2; // 0, 4, ..., 60
      if (col0 > row) {
        s_buf4[idx4] = fill4;
      } else if (col0 + 3 > row) {
        float4 v = s_buf4[idx4];
        if (col0 + 1 > row) v.y = fill_val;
        if (col0 + 2 > row) v.z = fill_val;
        if (col0 + 3 > row) v.w = fill_val;
        s_buf4[idx4] = v;
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int idx = tid; idx < SMEM_TOTAL; idx += bdim) {
    s[idx] = s_buf[idx];
  }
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
    std::fprintf(stderr, "Unsupported --impl %s for ah12_causal_mask\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int n = SMEM_N;
    constexpr size_t total = static_cast<size_t>(SMEM_TOTAL);
    constexpr size_t bytes = total * sizeof(float);

    std::vector<float> h_init(total), h_out(total, 0.0f);
    for (size_t i = 0; i < total; ++i) {
      h_init[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }

    float* d_s = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_s, h_init.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      causal_mask_smem_kernel<<<1, SMEM_THREADS>>>(d_s, SMEM_REPS, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_s, bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      std::vector<float> h_ref = h_init;
      causal_mask(h_ref.data(), n);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        float g = h_out[i];
        float r = h_ref[i];
        if (std::isinf(r)) {
          if (!(std::isinf(g) && (std::signbit(g) == std::signbit(r)))) {
            ++vs.mismatch_count;
          }
        } else {
          double diff =
              std::fabs(static_cast<double>(g) - static_cast<double>(r));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          if (diff > 0.0) ++vs.mismatch_count;
        }
      }
      vs.max_rel_err = vs.max_abs_err;
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah12_causal_mask";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + "x" + std::to_string(n) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * total;
    rec.flops = 0.0;
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      (static_cast<double>(n) * static_cast<double>(n - 1) * 0.5) *
                      sizeof(float);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS causal mask (64x64, 16KB SMEM, grid=1, block=512, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
  } else if (cli.tier == "sm1") {
    n = 512;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 4096;
  } else if (cli.tier == "custom") {
    n = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(n) * n;
  const size_t bytes = total * sizeof(float);
  std::vector<float> h_init(total), h_out(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    h_init[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }

  float* d_s = nullptr;
  CUDA_CHECK(cudaMalloc(&d_s, bytes));
  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_s, h_init.data(), bytes, cudaMemcpyHostToDevice));
  });

  int threads = (n <= 32) ? 32 : 256;
  int blocks = n;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    causal_mask_kernel<<<blocks, threads>>>(d_s, n, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_s, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    std::vector<float> h_ref = h_init;
    causal_mask(h_ref.data(), n);
    vs.mode = "full";
    vs.checked_elements = total;
    for (size_t i = 0; i < total; ++i) {
      float g = h_out[i];
      float r = h_ref[i];
      if (std::isinf(r)) {
        if (!(std::isinf(g) && (std::signbit(g) == std::signbit(r)))) {
          ++vs.mismatch_count;
        }
      } else {
        double diff = std::fabs(static_cast<double>(g) - static_cast<double>(r));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0) ++vs.mismatch_count;
      }
    }
    vs.max_rel_err = vs.max_abs_err;
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_s));

  BenchRecord rec;
  rec.case_id = "ah12_causal_mask";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + "x" + std::to_string(n);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  // Upper-triangle stores: n*(n-1)/2 floats written
  rec.bytes_moved = (static_cast<double>(n) * static_cast<double>(n - 1) * 0.5) *
                    sizeof(float);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "in-place upper-triangle -INF causal mask (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
