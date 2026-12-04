// ============================================================================
// File: backends/gpu_nv/case_world/cw15_lagrange.cu
// Description:
//     CUDA/HIP benchmark for Case World 15 lagrange_interpolation:
//         Batched Lagrange polynomial interpolation in FP32.
//     Links directly against
//         app/case_world/15_lagrange_interpolation/cw15_lagrange_interpolation.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
float lagrange_interpolation(const float* xp, const float* yp, int n, float x);
}

static constexpr int CW15_SMEM_THREADS = 256;
static constexpr int CW15_SMEM_N = 8;
static constexpr int CW15_SMEM_BATCH = 4096;
static constexpr int CW15_SMEM_REPS = 64;

__global__ void cw15_lagrange_smem_kernel(const float* __restrict__ xp,
                                          const float* __restrict__ yp,
                                          const float* __restrict__ xs,
                                          float* __restrict__ out, int reps,
                                          uint64_t* __restrict__ d_cyc) {
  // 8*4*2 (64B) + 4096*4*2 (32KB) = ~32.1KB (<= 48KB)
  __shared__ float s_xp[CW15_SMEM_N];
  __shared__ float s_yp[CW15_SMEM_N];
  __shared__ float s_xs[CW15_SMEM_BATCH];
  __shared__ float s_out[CW15_SMEM_BATCH];

  const int tid = threadIdx.x;
  for (int i = tid; i < CW15_SMEM_N; i += blockDim.x) {
    s_xp[i] = xp[i];
    s_yp[i] = yp[i];
  }
  for (int b = tid; b < CW15_SMEM_BATCH; b += blockDim.x) {
    s_xs[b] = xs[b];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  constexpr int n = CW15_SMEM_N;
  float rxp[CW15_SMEM_N];
  float rw[CW15_SMEM_N];
  bool all_valid = true;
#pragma unroll
  for (int i = 0; i < n; ++i) {
    rxp[i] = s_xp[i];
  }
#pragma unroll
  for (int i = 0; i < n; ++i) {
    float denom = 1.0f;
#pragma unroll
    for (int j = 0; j < n; ++j) {
      if (j != i) {
        float d = rxp[i] - rxp[j];
        if (d == 0.0f) all_valid = false;
        denom *= d;
      }
    }
    rw[i] = all_valid ? (s_yp[i] / denom) : 0.0f;
  }

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float delta =
        (r < reps - 1) ? (1e-4f * static_cast<float>(reps - 1 - r)) : 0.0f;
    for (int b = tid; b < CW15_SMEM_BATCH; b += blockDim.x) {
      float x = s_xs[b] + delta;
      float dx[CW15_SMEM_N];
#pragma unroll
      for (int i = 0; i < n; ++i) dx[i] = x - rxp[i];
      float y = 0.0f;
#pragma unroll
      for (int i = 0; i < n; ++i) {
        float prod = rw[i];
#pragma unroll
        for (int j = 0; j < n; ++j) {
          if (j != i) prod *= dx[j];
        }
        y += prod;
      }
      s_out[b] = all_valid ? y : 0.0f;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int b = tid; b < CW15_SMEM_BATCH; b += blockDim.x) {
    out[b] = s_out[b];
  }
}

__global__ void cw15_lagrange_kernel(const float* __restrict__ xp,
                                     const float* __restrict__ yp, int n,
                                     const float* __restrict__ xs,
                                     float* __restrict__ out, int batch,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = idx; b < batch; b += stride) {
    float x = xs[b];
    float y = 0.0f;
    bool valid = (n > 0);
    for (int i = 0; i < n && valid; ++i) {
      float li = 1.0f;
      float xpi = xp[i];
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        float den = xpi - xp[j];
        if (den == 0.0f) {
          y = 0.0f;
          valid = false;
          break;
        }
        li *= (x - xp[j]) / den;
      }
      if (valid) {
        y += yp[i] * li;
      }
    }
    out[b] = y;
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw15_lagrange (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = CW15_SMEM_BATCH;
    const int n = CW15_SMEM_N;
    std::vector<float> h_xp(n, 0.0f);
    std::vector<float> h_yp(n, 0.0f);
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < n; ++i) {
      double theta = kPi * (2.0 * i + 1.0) / (2.0 * n);
      float xk = static_cast<float>(-std::cos(theta));
      h_xp[i] = xk;
      h_yp[i] = 0.5f * xk * xk * xk - 0.75f * xk * xk + 1.25f * xk - 0.5f;
    }

    std::vector<float> h_xs(batch, 0.0f);
    std::vector<float> h_out(batch, 0.0f);
    for (int b = 0; b < batch; ++b) {
      float u = static_cast<float>((b * 53 + 11) % 1021) / 1020.0f;
      h_xs[b] = -0.95f + 1.90f * u;
    }

    float *d_xp = nullptr, *d_yp = nullptr, *d_xs = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t knot_bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t batch_bytes = static_cast<size_t>(batch) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_xp, knot_bytes));
    CUDA_CHECK(cudaMalloc(&d_yp, knot_bytes));
    CUDA_CHECK(cudaMalloc(&d_xs, batch_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, batch_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_xp, h_xp.data(), knot_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_yp, h_yp.data(), knot_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), batch_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw15_lagrange_smem_kernel<<<1, CW15_SMEM_THREADS>>>(
          d_xp, d_yp, d_xs, d_out, CW15_SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) {
      launch_smem();
    }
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
    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    size_t mid = us_samples.size() / 2;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = (us_samples.size() % 2 == 1)
                           ? us_samples[mid]
                           : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, batch_bytes, cudaMemcpyDeviceToHost));
    });

    double smem_hw_cycles =
        (cyc_samples.size() % 2 == 1)
            ? cyc_samples[mid]
            : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      constexpr double tol = 1e-4;
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      for (int b = 0; b < batch; ++b) {
        float ref = lagrange_interpolation(h_xp.data(), h_yp.data(), n, h_xs[b]);
        double abs_err = std::fabs(static_cast<double>(h_out[b]) -
                                   static_cast<double>(ref));
        double denom = std::max(1.0, std::fabs(static_cast<double>(ref)));
        double rel_err = abs_err / denom;
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
        if (abs_err > tol) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_xp));
    CUDA_CHECK(cudaFree(d_yp));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t factors_per_query =
        static_cast<uint64_t>(n) * static_cast<uint64_t>(n - 1);
    const uint64_t denom_count = static_cast<uint64_t>(CW15_SMEM_REPS) *
                                 static_cast<uint64_t>(batch) *
                                 factors_per_query;

    BenchRecord rec;
    rec.case_id = "cw15_lagrange";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" +
                     std::to_string(n) + ",reps=" +
                     std::to_string(CW15_SMEM_REPS);
    rec.denom_type = "factor";
    rec.denom_count = denom_count;
    rec.flops = static_cast<double>(CW15_SMEM_REPS) *
                static_cast<double>(batch) *
                (4.0 * static_cast<double>(factors_per_query) + 2.0 * n);
    rec.bytes_moved = static_cast<double>(CW15_SMEM_REPS) *
                      static_cast<double>(2 * knot_bytes + 2 * batch_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW15_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = smem_hw_cycles;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int n = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 8;
  } else if (cli.tier == "sm1") {
    batch = 4096;
    n = 8;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    n = 12;
  } else if (cli.tier == "custom") {
    batch = 8192;
    n = 8;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  // Chebyshev nodes on [-1, 1] keep Lagrange conditioning well-behaved in FP32.
  std::vector<float> h_xp(n, 0.0f);
  std::vector<float> h_yp(n, 0.0f);
  constexpr double kPi = 3.14159265358979323846;
  for (int i = 0; i < n; ++i) {
    double theta = kPi * (2.0 * i + 1.0) / (2.0 * n);
    float xk = static_cast<float>(-std::cos(theta));
    h_xp[i] = xk;
    h_yp[i] = 0.5f * xk * xk * xk - 0.75f * xk * xk + 1.25f * xk - 0.5f;
  }

  std::vector<float> h_xs(batch, 0.0f);
  std::vector<float> h_out(batch, 0.0f);
  for (int b = 0; b < batch; ++b) {
    float u = static_cast<float>((b * 53 + 11) % 1021) / 1020.0f;
    h_xs[b] = -0.95f + 1.90f * u;
  }

  float *d_xp = nullptr, *d_yp = nullptr, *d_xs = nullptr, *d_out = nullptr;
  const size_t knot_bytes = static_cast<size_t>(n) * sizeof(float);
  const size_t batch_bytes = static_cast<size_t>(batch) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_xp, knot_bytes));
  CUDA_CHECK(cudaMalloc(&d_yp, knot_bytes));
  CUDA_CHECK(cudaMalloc(&d_xs, batch_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, batch_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_xp, h_xp.data(), knot_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_yp, h_yp.data(), knot_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), batch_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? (((batch + 31) / 32) * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw15_lagrange_kernel<<<blocks, threads>>>(d_xp, d_yp, n, d_xs, d_out,
                                              batch, sm_hits);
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
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, batch_bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    constexpr double tol = 1e-4;
    const int check_batch = std::min(batch, 64);
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    for (int b = 0; b < check_batch; ++b) {
      float ref = lagrange_interpolation(h_xp.data(), h_yp.data(), n, h_xs[b]);
      double abs_err = std::fabs(static_cast<double>(h_out[b]) -
                                 static_cast<double>(ref));
      double denom = std::max(1.0, std::fabs(static_cast<double>(ref)));
      double rel_err = abs_err / denom;
      if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
      if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
      if (abs_err > tol) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_xp));
  CUDA_CHECK(cudaFree(d_yp));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_out));

  const uint64_t factors_per_query =
      (n > 1) ? (static_cast<uint64_t>(n) * static_cast<uint64_t>(n - 1)) : 0ull;
  const uint64_t denom_count =
      static_cast<uint64_t>(batch) * factors_per_query;

  BenchRecord rec;
  rec.case_id = "cw15_lagrange";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "factor";
  rec.denom_count = denom_count;
  rec.flops = static_cast<double>(batch) *
              (4.0 * static_cast<double>(factors_per_query) + 2.0 * n);
  rec.bytes_moved = static_cast<double>(2 * knot_bytes + 2 * batch_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Batched Lagrange interpolation FP32; 1 thread per query";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
