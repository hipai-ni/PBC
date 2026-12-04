// ============================================================================
// File: backends/gpu_nv/case_world/cw19_maxpool1d.cu
// Description:
//     CUDA/HIP benchmark for Case World 19 MaxPool (1D):
//         1D max pooling in signed int32 over complete windows [i, i + ksize).
//     Links directly against app/case_world/19_MaxPool/cw19_MaxPool.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void MaxPool(const int32_t* x, int32_t n, int32_t ksize, int32_t stride,
             int32_t* y, int32_t* out_n);
}

__global__ void cw19_maxpool1d_kernel(const int32_t* __restrict__ x,
                                      int32_t ksize, int32_t stride_val,
                                      int32_t out_n, int32_t* __restrict__ y,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t grid_stride = static_cast<int32_t>(blockDim.x * gridDim.x);
  for (int32_t m = idx; m < out_n; m += grid_stride) {
    int64_t base = static_cast<int64_t>(m) * stride_val;
    int32_t mx = x[base];
    for (int32_t j = 1; j < ksize; ++j) {
      int32_t v = x[base + j];
      if (v > mx) mx = v;
    }
    y[m] = mx;
  }
}

static constexpr int SMEM_N = 4096;
static constexpr int SMEM_K = 3;
static constexpr int SMEM_S = 2;
static constexpr int SMEM_OUT = (SMEM_N - SMEM_K) / SMEM_S + 1;  // 2047
static constexpr int SMEM_THREADS = 1024;
static constexpr int SMEM_REPS = 128;

__global__ void cw19_maxpool1d_smem_kernel(const int32_t* __restrict__ x,
                                           int32_t* __restrict__ y, int reps,
                                           uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_x[SMEM_N];
  __shared__ int32_t s_y[SMEM_OUT];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < SMEM_N; i += bdim) s_x[i] = x[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    // Each thread handles 4 contiguous outputs (9 loads instead of 12, zero stride-2 overlap waste)
    int m0 = tid * 4;
    if (m0 + 3 < SMEM_OUT) {
      int b0 = m0 << 1;
      int32_t x0 = s_x[b0],     x1 = s_x[b0 + 1], x2 = s_x[b0 + 2],
              x3 = s_x[b0 + 3], x4 = s_x[b0 + 4], x5 = s_x[b0 + 5],
              x6 = s_x[b0 + 6], x7 = s_x[b0 + 7], x8 = s_x[b0 + 8];
      s_y[m0]     = max(max(x0, x1), x2) + delta;
      s_y[m0 + 1] = max(max(x2, x3), x4) + delta;
      s_y[m0 + 2] = max(max(x4, x5), x6) + delta;
      s_y[m0 + 3] = max(max(x6, x7), x8) + delta;
    } else {
      for (int m = m0; m < SMEM_OUT; ++m) {
        int base = m << 1;
        s_y[m] = max(max(s_x[base], s_x[base + 1]), s_x[base + 2]) + delta;
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int m = tid; m < SMEM_OUT; m += bdim) y[m] = s_y[m];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int ksize_override = -1;
  int stride_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--ksize" && i + 1 < argc) {
      ksize_override = std::atoi(argv[++i]);
    } else if (arg == "--stride" && i + 1 < argc) {
      stride_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw19_maxpool1d (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t n = SMEM_N, ksize = SMEM_K, stride_val = SMEM_S, out_n = SMEM_OUT;
    std::vector<int32_t> h_x(n, 0), h_y(out_n, 0);
    for (int32_t i = 0; i < n; ++i) {
      if ((i & 255) == 0) h_x[i] = INT32_MIN;
      else if ((i & 255) == 127) h_x[i] = INT32_MAX;
      else h_x[i] = static_cast<int32_t>(((i * 1103515245u + 12345u) >> 8) & 0xFFFFu) - 32768;
    }

    int32_t *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = static_cast<size_t>(n) * sizeof(int32_t);
    const size_t out_bytes = static_cast<size_t>(out_n) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw19_maxpool1d_smem_kernel<<<1, SMEM_THREADS>>>(d_x, d_y, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(out_n);
    if (cli.verify) {
      std::vector<int32_t> h_ref(out_n, 0);
      int32_t ref_out_n = -1;
      MaxPool(h_x.data(), n, ksize, stride_val, h_ref.data(), &ref_out_n);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(out_n);
      vs.mismatch_count = (ref_out_n == out_n) ? 0 : 1;
      for (int32_t i = 0; i < out_n; ++i) {
        if (h_y[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_win = static_cast<uint64_t>(out_n) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw19_maxpool1d";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",K=" + std::to_string(ksize) +
                     ",S=" + std::to_string(stride_val) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "window";
    rec.denom_count = total_win;
    rec.flops = static_cast<double>(total_win) * (ksize - 1);
    rec.bytes_moved = static_cast<double>(in_bytes + out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 1D INT32 MaxPool (24 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 64;
  int32_t ksize = 3;
  int32_t stride_val = 2;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
    ksize = 3;
    stride_val = 2;
  } else if (cli.tier == "sm1") {
    n = 524288;
    ksize = 3;
    stride_val = 2;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16777216;
    ksize = 3;
    stride_val = 2;
  } else if (cli.tier == "custom") {
    n = 1048576;
    ksize = 3;
    stride_val = 2;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (ksize_override > 0) ksize = ksize_override;
  if (stride_override > 0) stride_val = stride_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int32_t out_n =
      (ksize > 0 && stride_val > 0 && n >= ksize)
          ? ((n - ksize) / stride_val + 1)
          : 0;
  if (out_n <= 0) {
    std::fprintf(stderr, "Invalid MaxPool1D configuration: n=%d ksize=%d stride=%d\n",
                 n, ksize, stride_val);
    return 1;
  }

  std::vector<int32_t> h_x(static_cast<size_t>(n), 0);
  std::vector<int32_t> h_y(static_cast<size_t>(out_n), 0);
  for (int32_t i = 0; i < n; ++i) {
    if ((i & 255) == 0) {
      h_x[i] = INT32_MIN;
    } else if ((i & 255) == 127) {
      h_x[i] = INT32_MAX;
    } else {
      h_x[i] = static_cast<int32_t>(((i * 1103515245u + 12345u) >> 8) & 0xFFFFu) - 32768;
    }
  }

  int32_t *d_x = nullptr, *d_y = nullptr;
  const size_t in_bytes = static_cast<size_t>(n) * sizeof(int32_t);
  const size_t out_bytes = static_cast<size_t>(out_n) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, out_bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice)); });

  const int threads = (out_n < 256) ? (((out_n + 31) / 32) * 32) : 256;
  int blocks = (out_n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw19_maxpool1d_kernel<<<blocks, threads>>>(d_x, ksize, stride_val, out_n,
                                               d_y, sm_hits);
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
      [&]() { CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, out_bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(out_n);
  if (cli.verify) {
    const int32_t check_windows = (out_n <= 262144) ? out_n : 65536;
    const int32_t check_n_in = (check_windows - 1) * stride_val + ksize;
    std::vector<int32_t> h_ref(static_cast<size_t>(check_windows), 0);
    int32_t ref_out_n = -1;
    MaxPool(h_x.data(), check_n_in, ksize, stride_val, h_ref.data(), &ref_out_n);
    vs.mode = (check_windows == out_n) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_windows);
    vs.mismatch_count = (ref_out_n == check_windows) ? 0 : 1;
    for (int32_t i = 0; i < check_windows; ++i) {
      if (h_y[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_y[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "cw19_maxpool1d";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",K=" + std::to_string(ksize) +
                   ",S=" + std::to_string(stride_val) +
                   ",Out=" + std::to_string(out_n);
  rec.denom_type = "window";
  rec.denom_count = static_cast<uint64_t>(out_n);
  rec.flops = static_cast<double>(out_n) *
              static_cast<double>(ksize > 1 ? (ksize - 1) : 1);
  rec.bytes_moved = static_cast<double>(in_bytes + out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "1D signed INT32 MaxPool; 1 thread per output window";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
