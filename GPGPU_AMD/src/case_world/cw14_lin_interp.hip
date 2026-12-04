// ============================================================================
// File: backends/gpu_nv/case_world/cw14_lin_interp.cu
// Description:
//     CUDA/HIP benchmark for Case World 14 linear_interpolation:
//         Batched piecewise linear interpolation in FP32 over non-decreasing knots.
//     Links directly against
//         app/case_world/14_linear_interpolation/cw14_linear_interpolation.c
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
float linear_interpolation(const float* xp, const float* yp, int n, float x);
}

static constexpr int CW14_SMEM_THREADS = 256;
static constexpr int CW14_SMEM_N = 64;
static constexpr int CW14_SMEM_BATCH = 4096;
static constexpr int CW14_SMEM_REPS = 64;

__global__ void cw14_lin_interp_smem_kernel(const float* __restrict__ xp,
                                            const float* __restrict__ yp,
                                            const float* __restrict__ xs,
                                            float* __restrict__ out, int reps,
                                            uint64_t* __restrict__ d_cyc) {
  // 64*4*2 (0.5KB) + 4096*4*2 (32KB) = 32.5KB (<= 48KB)
  __shared__ float s_xp[CW14_SMEM_N];
  __shared__ float s_yp[CW14_SMEM_N];
  __shared__ float s_xs[CW14_SMEM_BATCH];
  __shared__ float s_out[CW14_SMEM_BATCH];

  const int tid = threadIdx.x;
  for (int i = tid; i < CW14_SMEM_N; i += blockDim.x) {
    s_xp[i] = xp[i];
    s_yp[i] = yp[i];
  }
  for (int b = tid; b < CW14_SMEM_BATCH; b += blockDim.x) {
    s_xs[b] = xs[b];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int n = CW14_SMEM_N;  // 64
  const float x_lo_lim = s_xp[0];
  const float x_hi_lim = s_xp[n - 1];
  const float y_lo_lim = s_yp[0];
  const float y_hi_lim = s_yp[n - 1];
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float delta =
        (r < reps - 1) ? (1e-3f * static_cast<float>(reps - 1 - r)) : 0.0f;
    for (int b = tid; b < CW14_SMEM_BATCH; b += blockDim.x) {
      float x = s_xs[b] + delta;
      float res;
      if (x <= x_lo_lim) {
        res = y_lo_lim;
      } else if (x >= x_hi_lim) {
        res = y_hi_lim;
      } else {
        // 6-step branchless binary search for largest i in [0..62] with s_xp[i] <= x
        int lo = 0;
#pragma unroll
        for (int step = 32; step > 0; step >>= 1) {
          int mid = lo + step;
          if (mid < n - 1 && s_xp[mid] <= x) lo = mid;
        }
        float x0 = s_xp[lo];
        float x1 = s_xp[lo + 1];
        float den = x1 - x0;
        float t = (den == 0.0f) ? 0.0f : __fdividef(x - x0, den);
        res = fmaf(s_yp[lo + 1] - s_yp[lo], t, s_yp[lo]);
      }
      s_out[b] = res;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int b = tid; b < CW14_SMEM_BATCH; b += blockDim.x) {
    out[b] = s_out[b];
  }
}

__global__ void cw14_lin_interp_kernel(const float* __restrict__ xp,
                                       const float* __restrict__ yp, int n,
                                       const float* __restrict__ xs,
                                       float* __restrict__ out, int batch,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = idx; b < batch; b += stride) {
    float x = xs[b];
    float res = 0.0f;
    if (n <= 0) {
      res = 0.0f;
    } else if (x <= xp[0]) {
      res = yp[0];
    } else if (x >= xp[n - 1]) {
      res = yp[n - 1];
    } else {
      res = yp[n - 1];
      for (int i = 0; i < n - 1; ++i) {
        if (x >= xp[i] && x <= xp[i + 1]) {
          float den = xp[i + 1] - xp[i];
          if (den == 0.0f) {
            res = yp[i];
          } else {
            float t = (x - xp[i]) / den;
            res = yp[i] * (1.0f - t) + yp[i + 1] * t;
          }
          break;
        }
      }
    }
    out[b] = res;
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
    std::fprintf(stderr, "Unsupported --impl %s for cw14_lin_interp (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = CW14_SMEM_BATCH;
    const int n = CW14_SMEM_N;
    std::vector<float> h_xp(n, 0.0f);
    std::vector<float> h_yp(n, 0.0f);
    float acc_x = -8.0f;
    for (int i = 0; i < n; ++i) {
      if (i > 0 && i != n / 2) {
        acc_x += 0.25f + 0.125f * static_cast<float>(i % 5);
      }
      h_xp[i] = acc_x;
      h_yp[i] = std::sin(acc_x * 0.5f) * 4.0f + 0.25f * acc_x;
    }

    std::vector<float> h_xs(batch, 0.0f);
    std::vector<float> h_out(batch, 0.0f);
    const float x_lo = h_xp.front() - 2.0f;
    const float x_hi = h_xp.back() + 2.0f;
    for (int b = 0; b < batch; ++b) {
      if (b == 0) {
        h_xs[b] = h_xp[n / 2];
      } else if (b == 1) {
        h_xs[b] = x_lo;
      } else if (b == 2) {
        h_xs[b] = x_hi;
      } else {
        float u = static_cast<float>((b * 37 + 13) % 1009) / 1008.0f;
        h_xs[b] = x_lo + u * (x_hi - x_lo);
      }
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
      cw14_lin_interp_smem_kernel<<<1, CW14_SMEM_THREADS>>>(
          d_xp, d_yp, d_xs, d_out, CW14_SMEM_REPS, d_cyc);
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
        float ref = linear_interpolation(h_xp.data(), h_yp.data(), n, h_xs[b]);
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

    const uint64_t denom_count = static_cast<uint64_t>(CW14_SMEM_REPS) *
                                 static_cast<uint64_t>(batch) *
                                 static_cast<uint64_t>(n);

    BenchRecord rec;
    rec.case_id = "cw14_lin_interp";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" +
                     std::to_string(n) + ",reps=" +
                     std::to_string(CW14_SMEM_REPS);
    rec.denom_type = "knot";
    rec.denom_count = denom_count;
    rec.flops = static_cast<double>(CW14_SMEM_REPS) *
                static_cast<double>(batch) * static_cast<double>(n + 5);
    rec.bytes_moved = static_cast<double>(CW14_SMEM_REPS) *
                      static_cast<double>(2 * knot_bytes + 2 * batch_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW14_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = smem_hw_cycles;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int n = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 16;
  } else if (cli.tier == "sm1") {
    batch = 4096;
    n = 64;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    n = 64;
  } else if (cli.tier == "custom") {
    batch = 8192;
    n = 64;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<float> h_xp(n, 0.0f);
  std::vector<float> h_yp(n, 0.0f);
  float acc_x = -8.0f;
  for (int i = 0; i < n; ++i) {
    if (i > 0 && i != n / 2) {
      acc_x += 0.25f + 0.125f * static_cast<float>(i % 5);
    }
    h_xp[i] = acc_x;
    h_yp[i] = std::sin(acc_x * 0.5f) * 4.0f + 0.25f * acc_x;
  }

  std::vector<float> h_xs(batch, 0.0f);
  std::vector<float> h_out(batch, 0.0f);
  const float x_lo = h_xp.front() - 2.0f;
  const float x_hi = h_xp.back() + 2.0f;
  for (int b = 0; b < batch; ++b) {
    if (b == 0) {
      h_xs[b] = h_xp[n / 2];  // exercises duplicate knot if n >= 2
    } else if (b == 1) {
      h_xs[b] = x_lo;
    } else if (b == 2) {
      h_xs[b] = x_hi;
    } else {
      float u = static_cast<float>((b * 37 + 13) % 1009) / 1008.0f;
      h_xs[b] = x_lo + u * (x_hi - x_lo);
    }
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
    cw14_lin_interp_kernel<<<blocks, threads>>>(d_xp, d_yp, n, d_xs, d_out,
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
      float ref = linear_interpolation(h_xp.data(), h_yp.data(), n, h_xs[b]);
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

  const uint64_t denom_count =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(n);

  BenchRecord rec;
  rec.case_id = "cw14_lin_interp";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "knot";
  rec.denom_count = denom_count;
  rec.flops = static_cast<double>(batch) * static_cast<double>(n + 5);
  rec.bytes_moved = static_cast<double>(2 * knot_bytes + 2 * batch_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Batched piecewise linear interpolation FP32; 1 thread per query";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
