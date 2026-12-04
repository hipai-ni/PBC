// ============================================================================
// File: cw30_fir.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 30_fir_lowpass (INT32):
//         y[i] = (int32_t) sum_{k=0, i-k>=0}^{taps-1} ((uint32_t)b[k] * (uint32_t)x[i-k])
//     Links directly against
//         app/case_world/30_fir_lowpass/cw30_fir_lowpass.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void fir_lowpass(const int32_t* x, int32_t n, const int32_t* b, int32_t taps,
                 int32_t* y);
}

static constexpr int CW30_BLOCK = 256;
static constexpr int CW30_MAX_SHARED_TAPS = 64;

__global__ void cw30_fir_tiled_kernel(const int32_t* __restrict__ x, int32_t n,
                                      const int32_t* __restrict__ b,
                                      int32_t taps, int32_t* __restrict__ y,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ uint32_t sb[CW30_MAX_SHARED_TAPS];
  __shared__ uint32_t sx[CW30_BLOCK + CW30_MAX_SHARED_TAPS];

  for (int k = threadIdx.x; k < taps; k += blockDim.x) {
    sb[k] = static_cast<uint32_t>(b[k]);
  }
  __syncthreads();

  int halo = (taps > 0) ? (taps - 1) : 0;
  int total_load = blockDim.x + halo;

  for (int base = blockIdx.x * blockDim.x; base < n;
       base += gridDim.x * blockDim.x) {
    for (int idx = threadIdx.x; idx < total_load; idx += blockDim.x) {
      int gidx = base - halo + idx;
      sx[idx] = (gidx >= 0 && gidx < n) ? static_cast<uint32_t>(x[gidx]) : 0u;
    }
    __syncthreads();

    int i = base + threadIdx.x;
    if (i < n) {
      uint32_t s = 0u;
      int center = threadIdx.x + halo;
      for (int k = 0; k < taps; ++k) {
        s += sb[k] * sx[center - k];
      }
      y[i] = static_cast<int32_t>(s);
    }
    __syncthreads();
  }
}

__global__ void cw30_fir_direct_kernel(const int32_t* __restrict__ x, int32_t n,
                                       const int32_t* __restrict__ b,
                                       int32_t taps, int32_t* __restrict__ y,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int i = idx; i < n; i += stride) {
    uint32_t s = 0u;
    for (int k = 0; k < taps; ++k) {
      int pos = i - k;
      if (pos >= 0) {
        s += static_cast<uint32_t>(b[k]) * static_cast<uint32_t>(x[pos]);
      }
    }
    y[i] = static_cast<int32_t>(s);
  }
}

static constexpr int CW30_SMEM_THREADS = 512;
static constexpr int CW30_SMEM_N = 4096;
static constexpr int CW30_SMEM_TAPS = 32;
static constexpr int CW30_SMEM_REPS = 64;

__global__ void cw30_fir_smem_kernel(const int32_t* __restrict__ x,
                                     const int32_t* __restrict__ b,
                                     int32_t* __restrict__ y,
                                     uint64_t* __restrict__ d_cyc) {
  // Padded input (32 leading zeros) eliminates inner-loop bounds branch;
  // 32 taps cached in registers eliminates repeated s_b loads (32.3KB <= 48KB).
  __shared__ uint32_t s_x[CW30_SMEM_N + CW30_SMEM_TAPS];
  __shared__ int32_t s_y[CW30_SMEM_N];
  __shared__ uint32_t s_b[CW30_SMEM_TAPS];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int k = tid; k < CW30_SMEM_TAPS; k += bdim) {
    s_x[k] = 0u;
    s_b[k] = static_cast<uint32_t>(b[k]);
  }
  for (int i = tid; i < CW30_SMEM_N; i += bdim) {
    s_x[CW30_SMEM_TAPS + i] = static_cast<uint32_t>(x[i]);
  }
  __syncthreads();

  uint32_t rb[CW30_SMEM_TAPS];
#pragma unroll
  for (int k = 0; k < CW30_SMEM_TAPS; ++k) {
    rb[k] = s_b[k];
  }

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW30_SMEM_REPS; ++rep) {
    uint32_t delta = static_cast<uint32_t>(CW30_SMEM_REPS - 1 - rep);
    // 4-point sliding window per thread: 35 SMEM loads for 4 outputs (3.66x fewer loads!)
    for (int i0 = tid * 4; i0 < CW30_SMEM_N; i0 += bdim * 4) {
      const uint32_t* xp = s_x + (CW30_SMEM_TAPS + i0);
      uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
      uint32_t w0 = xp[3], w1 = xp[2], w2 = xp[1];
#pragma unroll
      for (int k = 0; k < CW30_SMEM_TAPS; ++k) {
        uint32_t w3 = xp[-k];
        uint32_t bk = rb[k] + delta;
        s0 += bk * w3;
        s1 += bk * w2;
        s2 += bk * w1;
        s3 += bk * w0;
        w0 = w1; w1 = w2; w2 = w3;
      }
      s_y[i0]     = static_cast<int32_t>(s0);
      s_y[i0 + 1] = static_cast<int32_t>(s1);
      s_y[i0 + 2] = static_cast<int32_t>(s2);
      s_y[i0 + 3] = static_cast<int32_t>(s3);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < CW30_SMEM_N; i += bdim) {
    y[i] = s_y[i];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int taps_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--taps" && i + 1 < argc) {
      taps_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw30_fir (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int32_t n = CW30_SMEM_N;
    constexpr int32_t taps = CW30_SMEM_TAPS;

    std::vector<int32_t> h_x(n), h_b(taps, 0), h_y(n, 0);
    for (int32_t i = 0; i < n; ++i) {
      h_x[i] = static_cast<int32_t>(((i * 19 + 7) % 31) - 15);
    }
    for (int32_t k = 0; k < taps; ++k) {
      h_b[k] = static_cast<int32_t>(((k * 5 + 1) % 9) - 4);
      if (h_b[k] == 0) h_b[k] = 1;
    }

    int32_t *d_x = nullptr, *d_b = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    constexpr size_t x_bytes = static_cast<size_t>(n) * sizeof(int32_t);
    constexpr size_t b_bytes = static_cast<size_t>(taps) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw30_fir_smem_kernel<<<1, CW30_SMEM_THREADS>>>(d_x, d_b, d_y, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, x_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n);
    if (cli.verify) {
      std::vector<int32_t> h_ref(n, 0);
      fir_lowpass(h_x.data(), n, h_b.data(), taps, h_ref.data());
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(n);
      vs.mismatch_count = 0;
      for (int32_t i = 0; i < n; ++i) {
        if (h_y[i] != h_ref[i]) {
          ++vs.mismatch_count;
          double d = std::fabs(static_cast<double>(h_y[i]) -
                               static_cast<double>(h_ref[i]));
          if (d > vs.max_abs_err) vs.max_abs_err = d;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw30_fir";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",Taps=" + std::to_string(taps) +
                     ",reps=" + std::to_string(CW30_SMEM_REPS);
    rec.denom_type = "sample";
    rec.denom_count = static_cast<uint64_t>(CW30_SMEM_REPS) * static_cast<uint64_t>(n);
    rec.flops = 2.0 * static_cast<double>(rec.denom_count) * static_cast<double>(taps);
    rec.bytes_moved = static_cast<double>(CW30_SMEM_REPS) *
                      (2.0 * static_cast<double>(x_bytes) + static_cast<double>(b_bytes));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW30_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, 32.1KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 16;
  int32_t taps = 4;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
    taps = 4;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 samples
    taps = 32;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 22;  // 4,194,304 samples
    taps = 32;
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 20);
    taps = (taps_override > 0) ? taps_override : 32;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (taps_override > 0) taps = taps_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_x(n), h_b(taps > 0 ? taps : 1, 0), h_y(n, 0);
  for (int32_t i = 0; i < n; ++i) {
    h_x[i] = static_cast<int32_t>(((i * 19 + 7) % 31) - 15);
  }
  for (int32_t k = 0; k < taps; ++k) {
    h_b[k] = static_cast<int32_t>(((k * 5 + 1) % 9) - 4);
    if (h_b[k] == 0) h_b[k] = 1;
  }

  int32_t *d_x = nullptr, *d_b = nullptr, *d_y = nullptr;
  const size_t x_bytes = static_cast<size_t>(n) * sizeof(int32_t);
  const size_t b_bytes = static_cast<size_t>(taps > 0 ? taps : 1) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
  CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, x_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
  });

  const bool use_tiled = (taps >= 0 && taps <= CW30_MAX_SHARED_TAPS);
  const int threads =
      use_tiled ? ((n < CW30_BLOCK) ? ((n + 31) / 32 * 32) : CW30_BLOCK) : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    if (use_tiled) {
      cw30_fir_tiled_kernel<<<blocks, threads>>>(d_x, n, d_b, taps, d_y,
                                                 sm_hits);
    } else {
      cw30_fir_direct_kernel<<<blocks, threads>>>(d_x, n, d_b, taps, d_y,
                                                  sm_hits);
    }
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, x_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    const int32_t check_n = (n < 65536) ? n : 65536;
    std::vector<int32_t> h_ref(check_n, 0);
    fir_lowpass(h_x.data(), check_n, h_b.data(), taps, h_ref.data());

    vs.mode = (check_n == n) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_n);
    vs.mismatch_count = 0;
    for (int32_t i = 0; i < check_n; ++i) {
      if (h_y[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double d = std::fabs(static_cast<double>(h_y[i]) -
                             static_cast<double>(h_ref[i]));
        if (d > vs.max_abs_err) vs.max_abs_err = d;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "cw30_fir";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",Taps=" + std::to_string(taps);
  rec.denom_type = "sample";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = 2.0 * static_cast<double>(n) * static_cast<double>(taps);
  rec.bytes_moved = 2.0 * static_cast<double>(x_bytes) + static_cast<double>(b_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = use_tiled
                  ? "shared-memory halo tiled 1D causal FIR (int32 wrap)"
                  : "direct grid-stride 1D causal FIR (int32 wrap)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
