// ============================================================================
// File: app/gpu/aihot_fp32/ah14_index_add.cu
// Description:
//     CUDA benchmark for AH14 Index Add (FP32):
//       out[idx[i], j] += val[i, j] (atomicAdd for duplicate indices)
//     Links directly against app/aihot_fp32/ah14_index_add/ah14_index_add.c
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
void index_add_fp32(float* out, const int* idx, const float* val, int n, int d);
}

namespace {

__global__ void index_add_fp32_kernel(float* __restrict__ out,
                                      const int* __restrict__ idx,
                                      const float* __restrict__ val, int n,
                                      int d, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    const int dst_row = idx[i];
    float* dst = out + static_cast<size_t>(dst_row) * d;
    const float* src = val + static_cast<size_t>(i) * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
      atomicAdd(&dst[j], src[j]);
    }
  }
}

constexpr int SMEM_N = 128;
constexpr int SMEM_D = 32;
constexpr int SMEM_R = 64;
constexpr int SMEM_VAL_ELEMS = SMEM_N * SMEM_D;  // 4096 floats = 16 KB
constexpr int SMEM_OUT_ELEMS = SMEM_R * SMEM_D;  // 2048 floats = 8 KB
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void index_add_fp32_smem_kernel(float* __restrict__ out,
                                           const int* __restrict__ idx,
                                           const float* __restrict__ val,
                                           int reps,
                                           uint64_t* __restrict__ d_cyc) {
  __shared__ float s_val[SMEM_VAL_ELEMS];
  __shared__ float s_out[SMEM_OUT_ELEMS];
  __shared__ int s_idx[SMEM_N];

  const int tid = threadIdx.x;
  for (int i = tid; i < SMEM_VAL_ELEMS; i += SMEM_THREADS) {
    s_val[i] = val[i];
  }
  for (int i = tid; i < SMEM_OUT_ELEMS; i += SMEM_THREADS) {
    s_out[i] = 0.0f;
  }
  if (tid < SMEM_N) {
    s_idx[tid] = idx[tid];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int col = tid & 31;
  const int row0 = tid >> 5;
  constexpr int ROW_STRIDE = SMEM_THREADS >> 5;  // 16 rows per step

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    if (r == reps - 1) {
      __syncthreads();
      for (int i = tid; i < SMEM_OUT_ELEMS; i += SMEM_THREADS) {
        s_out[i] = 0.0f;
      }
      __syncthreads();
    }
#pragma unroll
    for (int row = row0; row < SMEM_N; row += ROW_STRIDE) {
      const int dst_row = s_idx[row];
      atomicAdd(&s_out[(dst_row << 5) + col], s_val[(row << 5) + col]);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_OUT_ELEMS; i += SMEM_THREADS) {
    out[i] = s_out[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, d_ov = -1, out_rows_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else if (arg == "--out-rows" && i + 1 < argc) {
      out_rows_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah14_index_add\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int n = SMEM_N;
    constexpr int d = SMEM_D;
    constexpr int out_rows = SMEM_R;
    constexpr size_t val_elems = static_cast<size_t>(SMEM_VAL_ELEMS);
    constexpr size_t out_elems = static_cast<size_t>(SMEM_OUT_ELEMS);

    std::vector<float> h_val(val_elems), h_out(out_elems, 0.0f);
    std::vector<int> h_idx(n);
    for (size_t i = 0; i < val_elems; ++i) {
      h_val[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.01f;
    }
    uint32_t rng = 0x2468ace1u;
    for (int i = 0; i < n; ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_idx[i] = static_cast<int>(rng % static_cast<uint32_t>(out_rows));
    }

    float *d_val = nullptr, *d_out = nullptr;
    int* d_idx = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_val, val_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), val_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(),
                            static_cast<size_t>(n) * sizeof(int),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_out, 0, out_elems * sizeof(float)));
    });

    auto launch_smem = [&]() {
      index_add_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_out, d_idx, d_val,
                                                      SMEM_REPS, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems;
    if (cli.verify) {
      std::vector<float> h_ref(out_elems, 0.0f);
      index_add_fp32(h_ref.data(), h_idx.data(), h_val.data(), n, d);
      vs.mode = "full";
      vs.checked_elements = out_elems;
      const double tol_abs = 1e-4;
      const double tol_rel = 1e-4;
      for (size_t i = 0; i < out_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) -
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

    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah14_index_add";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d) +
                     ",R=" + std::to_string(out_rows) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * val_elems;
    rec.flops = static_cast<double>(SMEM_REPS) * static_cast<double>(val_elems);
    rec.bytes_moved =
        static_cast<double>(SMEM_REPS) *
        (3.0 * static_cast<double>(val_elems) * sizeof(float) +
         static_cast<double>(n) * sizeof(int));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS atomicAdd scatter-add (N=128,D=32,R=64, 24.5KB SMEM, grid=1, block=512, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 16, d = 16, out_rows = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
    d = 16;
    out_rows = 16;
  } else if (cli.tier == "sm1") {
    n = 1024;
    d = 256;
    out_rows = 512;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16384;
    d = 1024;
    out_rows = 4096;
  } else if (cli.tier == "custom") {
    n = 4096;
    d = 512;
    out_rows = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (d_ov > 0) d = d_ov;
  if (out_rows_ov > 0) out_rows = out_rows_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t val_elems = static_cast<size_t>(n) * d;
  const size_t out_elems = static_cast<size_t>(out_rows) * d;
  std::vector<float> h_val(val_elems), h_out(out_elems, 0.0f);
  std::vector<int> h_idx(n);

  for (size_t i = 0; i < val_elems; ++i) {
    h_val[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.01f;
  }
  // Controlled collisions (avg ~4 hits per output row in full tier, %7 in upu tier)
  const int mod_rows = (cli.tier == "upu") ? 7 : out_rows;
  uint32_t rng = 0x2468ace1u;
  for (int i = 0; i < n; ++i) {
    if (cli.tier == "upu") {
      h_idx[i] = i % mod_rows;
    } else {
      rng = rng * 1664525u + 1013904223u;
      h_idx[i] = static_cast<int>(rng % static_cast<uint32_t>(out_rows));
    }
  }

  float *d_val = nullptr, *d_out = nullptr;
  int* d_idx = nullptr;
  CUDA_CHECK(cudaMalloc(&d_val, val_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(n) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), val_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), static_cast<size_t>(n) * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, out_elems * sizeof(float)));
  });

  int threads = 256;
  if (d <= 32) {
    threads = 32;
  } else if (d <= 128) {
    threads = 128;
  }
  int blocks = n;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    index_add_fp32_kernel<<<blocks, threads>>>(d_out, d_idx, d_val, n, d, sm_hits);
    CUDA_CHECK(cudaGetLastError());
  };

  // Single clean pass from zeroed d_out for exact verification + SM probing
  SmProbeBuffer sm_probe;
  sm_probe.init(dev.total_sms);
  launch(sm_probe.d_hits);
  CUDA_CHECK(cudaDeviceSynchronize());
  int active_sms = sm_probe.count_active_sms(dev.total_sms);
  sm_probe.destroy();

  double d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  // Timed steady-state passes (d_val is small, stays finite across warmup+iters)
  TimingStats timing =
      measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  timing.h2d_us = h2d_us;
  timing.d2h_us = d2h_us;

  VerifyStats vs;
  vs.total_elements = out_elems;
  if (cli.verify) {
    std::vector<float> h_ref(out_elems, 0.0f);
    index_add_fp32(h_ref.data(), h_idx.data(), h_val.data(), n, d);
    vs.mode = "full";
    vs.checked_elements = out_elems;
    const double tol_abs = 1e-4;
    const double tol_rel = 1e-4;
    for (size_t i = 0; i < out_elems; ++i) {
      double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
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

  CUDA_CHECK(cudaFree(d_val));
  CUDA_CHECK(cudaFree(d_idx));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah14_index_add";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d) +
                   ",R=" + std::to_string(out_rows);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(val_elems);
  rec.flops = static_cast<double>(val_elems);
  // Read val + atomic RMW on out (~3x val_elems floats + idx)
  rec.bytes_moved = 3.0 * static_cast<double>(val_elems) * sizeof(float) +
                    static_cast<double>(n) * sizeof(int);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "FP32 atomicAdd scatter-add across rows (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
