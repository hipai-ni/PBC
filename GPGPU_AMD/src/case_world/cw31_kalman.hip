// ============================================================================
// File: backends/gpu_nv/case_world/cw31_kalman.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 31: 1D Scalar Kalman Filter (FP32).
//     Links directly against app/case_world/31_kalman_filter/cw31_kalman_filter.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void kalman_filter(const float* z, int n, float q, float r,
                   float* x_est, float* p_est);
}

__global__ void cw31_kalman_kernel(const float* __restrict__ z,
                                   float* __restrict__ x_est,
                                   float* __restrict__ p_est,
                                   int batch, int n, float q, float r,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  if (n <= 0) return;

  for (int b = tid; b < batch; b += stride) {
    const float* zb = z + static_cast<size_t>(b) * n;
    float* xb = x_est + static_cast<size_t>(b) * n;
    float* pb = p_est + static_cast<size_t>(b) * n;

    float x = zb[0];
    float p = 1.0f;
    for (int i = 0; i < n; ++i) {
      float x_pred = x;
      float p_pred = p + q;
      float den = p_pred + r;
      float K = (den == 0.0f) ? 1.0f : (p_pred / den);
      x = x_pred + K * (zb[i] - x_pred);
      p = (1.0f - K) * p_pred;
      xb[i] = x;
      pb[i] = p;
    }
  }
}

static constexpr int CW31_SMEM_THREADS = 256;
static constexpr int CW31_SMEM_BATCH = 256;
static constexpr int CW31_SMEM_N = 12;
static constexpr int CW31_SMEM_REPS = 64;

__global__ void cw31_kalman_smem_kernel(const float* __restrict__ z,
                                        float* __restrict__ x_est,
                                        float* __restrict__ p_est,
                                        float q, float r,
                                        uint64_t* __restrict__ d_cyc) {
  // Transposed layout [N][BATCH] for zero bank conflicts:
  // 12*256*4 * 3 = 36KB <= 48KB
  __shared__ float s_z[CW31_SMEM_N][CW31_SMEM_BATCH];
  __shared__ float s_x[CW31_SMEM_N][CW31_SMEM_BATCH];
  __shared__ float s_p[CW31_SMEM_N][CW31_SMEM_BATCH];

  const int tid = threadIdx.x;
  const float* g_z = z + static_cast<size_t>(tid) * CW31_SMEM_N;
  for (int i = 0; i < CW31_SMEM_N; ++i) {
    s_z[i][tid] = g_z[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW31_SMEM_REPS; ++rep) {
    float q_r = q + 1e-4f * static_cast<float>(CW31_SMEM_REPS - 1 - rep);
    float x = s_z[0][tid];
    float p = 1.0f;
#pragma unroll 4
    for (int i = 0; i < CW31_SMEM_N; ++i) {
      float x_pred = x;
      float p_pred = p + q_r;
      float den = p_pred + r;
      float K = (den == 0.0f) ? 1.0f : __fdividef(p_pred, den);
      x = fmaf(K, s_z[i][tid] - x_pred, x_pred);
      p = (1.0f - K) * p_pred;
      s_x[i][tid] = x;
      s_p[i][tid] = p;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  float* g_x = x_est + static_cast<size_t>(tid) * CW31_SMEM_N;
  float* g_p = p_est + static_cast<size_t>(tid) * CW31_SMEM_N;
  for (int i = 0; i < CW31_SMEM_N; ++i) {
    g_x[i] = s_x[i][tid];
    g_p[i] = s_p[i][tid];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw31_kalman (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW31_SMEM_BATCH;
    constexpr int n = CW31_SMEM_N;
    constexpr float q = 0.05f;
    constexpr float r = 0.25f;
    constexpr size_t total_samples = static_cast<size_t>(batch) * static_cast<size_t>(n);
    constexpr size_t bytes = total_samples * sizeof(float);

    std::vector<float> h_z(total_samples);
    std::vector<float> h_x_est(total_samples, 0.0f);
    std::vector<float> h_p_est(total_samples, 0.0f);

    for (int b = 0; b < batch; ++b) {
      float base = 4.0f + 0.1f * static_cast<float>(b % 37);
      for (int i = 0; i < n; ++i) {
        float noise = 0.25f * std::sin(static_cast<float>((b * 13 + i * 7) % 97));
        h_z[static_cast<size_t>(b) * n + i] = base + 0.02f * static_cast<float>(i) + noise;
      }
    }

    float *d_z = nullptr, *d_x_est = nullptr, *d_p_est = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_z, bytes));
    CUDA_CHECK(cudaMalloc(&d_x_est, bytes));
    CUDA_CHECK(cudaMalloc(&d_p_est, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us(
        [&]() { CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), bytes, cudaMemcpyHostToDevice)); });

    auto launch_smem = [&]() {
      cw31_kalman_smem_kernel<<<1, CW31_SMEM_THREADS>>>(d_z, d_x_est, d_p_est, q, r, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < cli.warmup; ++i) launch_smem();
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
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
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
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_x_est.data(), d_x_est, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_p_est.data(), d_p_est, bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_samples * 2;
    if (cli.verify) {
      const double tol = 1e-4;
      std::vector<float> ref_x(n), ref_p(n);
      vs.mode = "full";
      vs.checked_elements = total_samples * 2;
      for (int b = 0; b < batch; ++b) {
        size_t off = static_cast<size_t>(b) * n;
        kalman_filter(h_z.data() + off, n, q, r, ref_x.data(), ref_p.data());
        for (int i = 0; i < n; ++i) {
          double dx = std::fabs(static_cast<double>(h_x_est[off + i]) - static_cast<double>(ref_x[i]));
          double rx = dx / (std::fabs(static_cast<double>(ref_x[i])) + 1e-12);
          if (dx > vs.max_abs_err) vs.max_abs_err = dx;
          if (rx > vs.max_rel_err) vs.max_rel_err = rx;
          if (dx > tol) ++vs.mismatch_count;

          double dp = std::fabs(static_cast<double>(h_p_est[off + i]) - static_cast<double>(ref_p[i]));
          double rp = dp / (std::fabs(static_cast<double>(ref_p[i])) + 1e-12);
          if (dp > vs.max_abs_err) vs.max_abs_err = dp;
          if (rp > vs.max_rel_err) vs.max_rel_err = rp;
          if (dp > tol) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_x_est));
    CUDA_CHECK(cudaFree(d_p_est));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw31_kalman";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",reps=" + std::to_string(CW31_SMEM_REPS);
    rec.denom_type = "sample";
    rec.denom_count = static_cast<uint64_t>(CW31_SMEM_REPS) *
                      static_cast<uint64_t>(total_samples);
    rec.flops = 8.0 * static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(CW31_SMEM_REPS) * 3.0 * static_cast<double>(bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW31_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 36KB SMEM, clock64)";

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
    batch = 256;
    n = 64;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    n = 64;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    n = (n_override > 0) ? n_override : 64;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const float q = 0.05f;
  const float r = 0.25f;
  const size_t total_samples = static_cast<size_t>(batch) * static_cast<size_t>(n);

  std::vector<float> h_z(total_samples);
  std::vector<float> h_x_est(total_samples, 0.0f);
  std::vector<float> h_p_est(total_samples, 0.0f);

  const float ref_z8[8] = {4.0f, 4.6f, 4.9f, 5.1f, 4.8f, 5.2f, 5.05f, 4.95f};
  for (int b = 0; b < batch; ++b) {
    float base = 4.0f + 0.1f * static_cast<float>(b % 37);
    for (int i = 0; i < n; ++i) {
      if (b == 0 && n == 8) {
        h_z[static_cast<size_t>(b) * n + i] = ref_z8[i];
      } else {
        float noise = 0.25f * std::sin(static_cast<float>((b * 13 + i * 7) % 97));
        h_z[static_cast<size_t>(b) * n + i] = base + 0.02f * static_cast<float>(i) + noise;
      }
    }
  }

  float *d_z = nullptr, *d_x_est = nullptr, *d_p_est = nullptr;
  size_t bytes = total_samples * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_z, bytes));
  CUDA_CHECK(cudaMalloc(&d_x_est, bytes));
  CUDA_CHECK(cudaMalloc(&d_p_est, bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), bytes, cudaMemcpyHostToDevice)); });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw31_kalman_kernel<<<blocks, threads>>>(d_z, d_x_est, d_p_est, batch, n, q, r, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_x_est.data(), d_x_est, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_p_est.data(), d_p_est, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_samples * 2;
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    const double tol = 1e-4;
    std::vector<float> ref_x(n), ref_p(n);
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * static_cast<size_t>(n) * 2;
    for (int b = 0; b < verify_batch; ++b) {
      size_t off = static_cast<size_t>(b) * n;
      kalman_filter(h_z.data() + off, n, q, r, ref_x.data(), ref_p.data());
      for (int i = 0; i < n; ++i) {
        double dx = std::fabs(static_cast<double>(h_x_est[off + i]) - static_cast<double>(ref_x[i]));
        double rx = dx / (std::fabs(static_cast<double>(ref_x[i])) + 1e-12);
        if (dx > vs.max_abs_err) vs.max_abs_err = dx;
        if (rx > vs.max_rel_err) vs.max_rel_err = rx;
        if (dx > tol) ++vs.mismatch_count;

        double dp = std::fabs(static_cast<double>(h_p_est[off + i]) - static_cast<double>(ref_p[i]));
        double rp = dp / (std::fabs(static_cast<double>(ref_p[i])) + 1e-12);
        if (dp > vs.max_abs_err) vs.max_abs_err = dp;
        if (rp > vs.max_rel_err) vs.max_rel_err = rp;
        if (dp > tol) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_z));
  CUDA_CHECK(cudaFree(d_x_est));
  CUDA_CHECK(cudaFree(d_p_est));

  BenchRecord rec;
  rec.case_id = "cw31_kalman";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "sample";
  rec.denom_count = static_cast<uint64_t>(total_samples);
  rec.flops = 8.0 * static_cast<double>(total_samples);
  rec.bytes_moved = 3.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched 1D scalar Kalman filter (1 thread/track); FP32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
