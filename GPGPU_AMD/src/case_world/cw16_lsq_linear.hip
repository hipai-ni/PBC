// ============================================================================
// File: backends/gpu_nv/case_world/cw16_lsq_linear.cu
// Description:
//     CUDA/HIP benchmark for Case World 16 least_square_linear:
//         Batched ordinary least-squares linear fit y = a*x + b in FP32.
//     Links directly against
//         app/case_world/16_least_square_linear/cw16_least_square_linear.c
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
void least_square_linear(const float* x, const float* y, int n, float* a,
                         float* b);
}

static constexpr int CW16_SMEM_THREADS = 256;
static constexpr int CW16_SMEM_BATCH = 256;
static constexpr int CW16_SMEM_N = 16;
static constexpr int CW16_SMEM_REPS = 64;

__global__ void cw16_lsq_linear_smem_kernel(const float* __restrict__ x_all,
                                            const float* __restrict__ y_all,
                                            float* __restrict__ a_out,
                                            float* __restrict__ b_out, int reps,
                                            uint64_t* __restrict__ d_cyc) {
  // Transposed [N][BATCH] avoids 16-way bank conflicts:
  // 16*256*4*2 (32KB) + 256*4*2 (2KB) = 34KB (<= 48KB)
  __shared__ float s_x[CW16_SMEM_N][CW16_SMEM_BATCH];
  __shared__ float s_y[CW16_SMEM_N][CW16_SMEM_BATCH];
  __shared__ float s_a[CW16_SMEM_BATCH];
  __shared__ float s_b[CW16_SMEM_BATCH];

  const int tid = threadIdx.x;
  const int n = CW16_SMEM_N;
  const int base = tid * n;
  for (int i = 0; i < n; ++i) {
    s_x[i][tid] = x_all[base + i];
    s_y[i][tid] = y_all[base + i];
  }
  __syncthreads();

  volatile float* vs_x = &s_x[0][0];
  volatile float* vs_y = &s_y[0][0];
  volatile float* vs_a = s_a;
  volatile float* vs_b = s_b;

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float fn = static_cast<float>(n);
  const float inv_fn = 1.0f / fn;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float delta =
        (r < reps - 1) ? (1e-3f * static_cast<float>(reps - 1 - r)) : 0.0f;
    float sx = 0.0f;
    float sy = 0.0f;
    float sxx = 0.0f;
    float sxy = 0.0f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) {
      float xi = s_x[i][tid];
      float yi = s_y[i][tid] + delta;
      sx += xi;
      sy += yi;
      sxx = fmaf(xi, xi, sxx);
      sxy = fmaf(xi, yi, sxy);
    }
    float den = fmaf(fn, sxx, -sx * sx);
    if (den == 0.0f) {
      s_a[tid] = 0.0f;
      s_b[tid] = 0.0f;
    } else {
      float a = __fdividef(fmaf(fn, sxy, -sx * sy), den);
      float bb = fmaf(-a, sx, sy) * inv_fn;
      s_a[tid] = a;
      s_b[tid] = bb;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  a_out[tid] = s_a[tid];
  b_out[tid] = s_b[tid];
}

__global__ void cw16_lsq_linear_kernel(const float* __restrict__ x_all,
                                       const float* __restrict__ y_all, int n,
                                       float* __restrict__ a_out,
                                       float* __restrict__ b_out, int batch,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = idx; b < batch; b += stride) {
    if (n <= 0) {
      a_out[b] = 0.0f;
      b_out[b] = 0.0f;
      continue;
    }
    const float* x = x_all + static_cast<size_t>(b) * n;
    const float* y = y_all + static_cast<size_t>(b) * n;
    float sx = 0.0f;
    float sy = 0.0f;
    float sxx = 0.0f;
    float sxy = 0.0f;
    for (int i = 0; i < n; ++i) {
      float xi = x[i];
      float yi = y[i];
      sx += xi;
      sy += yi;
      sxx += xi * xi;
      sxy += xi * yi;
    }
    float fn = static_cast<float>(n);
    float den = fn * sxx - sx * sx;
    if (den == 0.0f) {
      a_out[b] = 0.0f;
      b_out[b] = 0.0f;
    } else {
      float a = (fn * sxy - sx * sy) / den;
      float bb = (sy - a * sx) / fn;
      a_out[b] = a;
      b_out[b] = bb;
    }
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
    std::fprintf(stderr, "Unsupported --impl %s for cw16_lsq_linear (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = CW16_SMEM_BATCH, n = CW16_SMEM_N;
    const size_t total_pairs = static_cast<size_t>(batch) * n;
    std::vector<float> h_x(total_pairs, 0.0f), h_y(total_pairs, 0.0f);
    std::vector<float> h_a(batch, 0.0f), h_b(batch, 0.0f);
    for (int b = 0; b < batch; ++b) {
      float* xb = h_x.data() + static_cast<size_t>(b) * n;
      float* yb = h_y.data() + static_cast<size_t>(b) * n;
      if (b == 15) {
        for (int i = 0; i < n; ++i) { xb[i] = 1.5f; yb[i] = static_cast<float>(i) * 0.5f - 2.0f; }
        continue;
      }
      float slope = -2.0f + 0.125f * static_cast<float>(b % 33);
      float intercept = -1.5f + 0.25f * static_cast<float>((b * 7) % 13);
      for (int i = 0; i < n; ++i) {
        float xi = -4.0f + (8.0f * static_cast<float>(i)) / static_cast<float>(n - 1);
        float noise = 0.05f * static_cast<float>(((b * 11 + i * 5) % 9) - 4);
        xb[i] = xi;
        yb[i] = slope * xi + intercept + noise;
      }
    }

    float *d_x = nullptr, *d_y = nullptr, *d_a = nullptr, *d_b = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t pair_bytes = total_pairs * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(batch) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_x, pair_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, pair_bytes));
    CUDA_CHECK(cudaMalloc(&d_a, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), pair_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), pair_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw16_lsq_linear_smem_kernel<<<1, CW16_SMEM_THREADS>>>(
          d_x, d_y, d_a, d_b, CW16_SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch) * 2;
    if (cli.verify) {
      constexpr double tol = 1e-4;
      vs.mode = "full";
      vs.checked_elements = vs.total_elements;
      for (int b = 0; b < batch; ++b) {
        float ref_a = 0.0f, ref_b = 0.0f;
        least_square_linear(h_x.data() + static_cast<size_t>(b) * n,
                            h_y.data() + static_cast<size_t>(b) * n, n, &ref_a, &ref_b);
        double err_a = std::fabs(static_cast<double>(h_a[b]) - static_cast<double>(ref_a));
        double err_b = std::fabs(static_cast<double>(h_b[b]) - static_cast<double>(ref_b));
        if (err_a > vs.max_abs_err) vs.max_abs_err = err_a;
        if (err_b > vs.max_abs_err) vs.max_abs_err = err_b;
        if (err_a > tol) ++vs.mismatch_count;
        if (err_b > tol) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t denom_count = static_cast<uint64_t>(total_pairs) * CW16_SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw16_lsq_linear";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",reps=" + std::to_string(CW16_SMEM_REPS);
    rec.denom_type = "pair";
    rec.denom_count = denom_count;
    rec.flops = static_cast<double>(batch) * (6.0 * n + 10.0) * CW16_SMEM_REPS;
    rec.bytes_moved = static_cast<double>(2 * pair_bytes + 2 * out_bytes) * CW16_SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW16_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident least-squares linear fit (transposed zero-bank-conflict, clock64)";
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

  const size_t total_pairs = static_cast<size_t>(batch) * static_cast<size_t>(n);
  std::vector<float> h_x(total_pairs, 0.0f);
  std::vector<float> h_y(total_pairs, 0.0f);
  std::vector<float> h_a(batch, 0.0f);
  std::vector<float> h_b(batch, 0.0f);

  for (int b = 0; b < batch; ++b) {
    float* xb = h_x.data() + static_cast<size_t>(b) * n;
    float* yb = h_y.data() + static_cast<size_t>(b) * n;
    if (b == 15 && batch > 16) {
      // Degenerate constant-x case exercises den == 0.0f branch.
      for (int i = 0; i < n; ++i) {
        xb[i] = 1.5f;
        yb[i] = static_cast<float>(i) * 0.5f - 2.0f;
      }
      continue;
    }
    float slope = -2.0f + 0.125f * static_cast<float>(b % 33);
    float intercept = -1.5f + 0.25f * static_cast<float>((b * 7) % 13);
    for (int i = 0; i < n; ++i) {
      float xi = -4.0f + (8.0f * static_cast<float>(i)) /
                             static_cast<float>(n > 1 ? (n - 1) : 1);
      float noise = 0.05f * static_cast<float>(((b * 11 + i * 5) % 9) - 4);
      xb[i] = xi;
      yb[i] = slope * xi + intercept + noise;
    }
  }

  float *d_x = nullptr, *d_y = nullptr, *d_a = nullptr, *d_b = nullptr;
  const size_t pair_bytes = total_pairs * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(batch) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_x, pair_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, pair_bytes));
  CUDA_CHECK(cudaMalloc(&d_a, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_b, out_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), pair_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), pair_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? (((batch + 31) / 32) * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw16_lsq_linear_kernel<<<blocks, threads>>>(d_x, d_y, n, d_a, d_b, batch,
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
    CUDA_CHECK(cudaMemcpy(h_a.data(), d_a, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b.data(), d_b, out_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch) * 2;
  if (cli.verify) {
    constexpr double tol = 1e-4;
    const int check_batch = std::min(batch, 64);
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch) * 2;
    for (int b = 0; b < check_batch; ++b) {
      float ref_a = 0.0f, ref_b = 0.0f;
      least_square_linear(h_x.data() + static_cast<size_t>(b) * n,
                          h_y.data() + static_cast<size_t>(b) * n, n, &ref_a,
                          &ref_b);
      double err_a = std::fabs(static_cast<double>(h_a[b]) -
                               static_cast<double>(ref_a));
      double err_b = std::fabs(static_cast<double>(h_b[b]) -
                               static_cast<double>(ref_b));
      double rel_a = err_a / std::max(1.0, std::fabs(static_cast<double>(ref_a)));
      double rel_b = err_b / std::max(1.0, std::fabs(static_cast<double>(ref_b)));
      if (err_a > vs.max_abs_err) vs.max_abs_err = err_a;
      if (err_b > vs.max_abs_err) vs.max_abs_err = err_b;
      if (rel_a > vs.max_rel_err) vs.max_rel_err = rel_a;
      if (rel_b > vs.max_rel_err) vs.max_rel_err = rel_b;
      if (err_a > tol) ++vs.mismatch_count;
      if (err_b > tol) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));

  BenchRecord rec;
  rec.case_id = "cw16_lsq_linear";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "pair";
  rec.denom_count = static_cast<uint64_t>(total_pairs);
  rec.flops = static_cast<double>(batch) * (6.0 * n + 10.0);
  rec.bytes_moved = static_cast<double>(2 * pair_bytes + 2 * out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Batched ordinary least-squares linear fit FP32; 1 thread per fit";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
