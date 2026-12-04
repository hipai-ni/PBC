// ============================================================================
// File: app/gpu/l1/l1_simple.cu
// Description:
//     CUDA benchmark for L1 Simple: Y[i] = (int32_t)((uint32_t)A[i] + (uint32_t)s)
//     Links directly against app/l1/1_simple/l1_simple.c (-DL1_REFERENCE_ONLY)
//     as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int l1_simple(const int32_t* A, int32_t* Y, int in_len, int32_t s);
}

__global__ void l1_simple_scalar_kernel(const int32_t* __restrict__ A,
                                        int32_t* __restrict__ Y, int n,
                                        uint32_t s_u, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    Y[i] = static_cast<int32_t>(static_cast<uint32_t>(A[i]) + s_u);
  }
}

__global__ void l1_simple_vec4_kernel(const int4* __restrict__ A4,
                                      int4* __restrict__ Y4, int n4,
                                      uint32_t s_u, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    int4 a = A4[i];
    int4 y;
    y.x = static_cast<int32_t>(static_cast<uint32_t>(a.x) + s_u);
    y.y = static_cast<int32_t>(static_cast<uint32_t>(a.y) + s_u);
    y.z = static_cast<int32_t>(static_cast<uint32_t>(a.z) + s_u);
    y.w = static_cast<int32_t>(static_cast<uint32_t>(a.w) + s_u);
    Y4[i] = y;
  }
}

constexpr int SMEM_MAX_N = 4096;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void l1_simple_smem_kernel(const int32_t* __restrict__ A,
                                      int32_t* __restrict__ Y, int n,
                                      uint32_t s_u, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ int32_t s_a[SMEM_MAX_N];
  alignas(16) __shared__ int32_t s_y[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_a[i] = A[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const int4* __restrict__ s_a4 = reinterpret_cast<const int4*>(s_a);
    int4* __restrict__ s_y4 = reinterpret_cast<int4*>(s_y);
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      uint32_t s_r = s_u + static_cast<uint32_t>(reps - 1 - r);
      for (int i = tid; i < n4; i += bdim) {
        int4 a = s_a4[i];
        int4 y;
        y.x = static_cast<int32_t>(static_cast<uint32_t>(a.x) + s_r);
        y.y = static_cast<int32_t>(static_cast<uint32_t>(a.y) + s_r);
        y.z = static_cast<int32_t>(static_cast<uint32_t>(a.z) + s_r);
        y.w = static_cast<int32_t>(static_cast<uint32_t>(a.w) + s_r);
        s_y4[i] = y;
      }
      asm volatile("" ::: "memory");
    }
  } else {
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      uint32_t s_r = s_u + static_cast<uint32_t>(reps - 1 - r);
      for (int i = tid; i < n; i += bdim) {
        s_y[i] = static_cast<int32_t>(static_cast<uint32_t>(s_a[i]) + s_r);
      }
      asm volatile("" ::: "memory");
    }
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    Y[i] = s_y[i];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int32_t scalar_s = static_cast<int32_t>(0x12340000u);

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--scalar" && i + 1 < argc) {
      scalar_s = static_cast<int32_t>(std::strtoul(argv[++i], nullptr, 0));
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for l1_simple (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int n = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
  } else if (cli.tier == "smem") {
    n = SMEM_MAX_N;
    default_grid_cap = 1;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 elements (1 MB in + 1 MB out) on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 24;  // 16,777,216 elements (64 MB in + 64 MB out)
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (cli.tier == "smem" && n > SMEM_MAX_N) {
    std::fprintf(stderr, "--n %d exceeds SMEM_MAX_N (%d) for --tier smem\n", n,
                 SMEM_MAX_N);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_A(n), h_Y(n, 0);
  for (int i = 0; i < n; ++i) {
    // Exercise normal values plus 32-bit unsigned wrap-around edge values.
    uint32_t v = (i % 97 == 0) ? (0xFFFFFFF0u + static_cast<uint32_t>(i & 0xFF))
                               : (0x01230000u + static_cast<uint32_t>(i));
    h_A[i] = static_cast<int32_t>(v);
  }

  int32_t *d_A = nullptr, *d_Y = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  CUDA_CHECK(cudaMalloc(&d_Y, bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice)); });

  const bool is_smem = (cli.tier == "smem");
  const bool use_vec4 = (!is_smem && n >= 4 && (n % 4 == 0));
  const int work_items = use_vec4 ? (n / 4) : n;
  const int default_threads =
      is_smem ? SMEM_THREADS
              : ((work_items < 256) ? ((work_items + 31) / 32 * 32) : 256);
  const int threads = (cli.block_size > 0) ? cli.block_size : default_threads;
  int blocks = is_smem ? 1 : ((work_items + threads - 1) / threads);
  if (!is_smem) {
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
  }

  uint32_t s_u = static_cast<uint32_t>(scalar_s);
  int active_sms = 1;
  double smem_hw_cycles = 0.0;
  TimingStats timing;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    auto launch_smem = [&]() {
      l1_simple_smem_kernel<<<1, threads>>>(d_A, d_Y, n, s_u, SMEM_REPS,
                                            d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) {
      launch_smem();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int runs = (cli.iters > 0) ? cli.iters : 1;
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
    CUDA_CHECK(cudaFree(d_cyc));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    size_t mid = us_samples.size() / 2;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = (us_samples.size() % 2 == 1)
                           ? us_samples[mid]
                           : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];

    smem_hw_cycles = (cyc_samples.size() % 2 == 1)
                         ? cyc_samples[mid]
                         : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);
    active_sms = 1;
  } else {
    auto launch = [&](uint32_t* sm_hits) {
      if (use_vec4) {
        l1_simple_vec4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const int4*>(d_A), reinterpret_cast<int4*>(d_Y),
            n / 4, s_u, sm_hits);
      } else {
        l1_simple_scalar_kernel<<<blocks, threads>>>(d_A, d_Y, n, s_u, sm_hits);
      }
      CUDA_CHECK(cudaGetLastError());
    };

    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();

    timing =
        measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<int32_t> h_ref(n, 0);
    int ret = l1_simple(h_A.data(), h_ref.data(), n, scalar_s);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    vs.mismatch_count = (ret == n) ? 0 : 1;
    for (int i = 0; i < n; ++i) {
      if (h_Y[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_Y[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_Y));

  BenchRecord rec;
  rec.case_id = "l1_simple";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = is_smem
                       ? ("N=" + std::to_string(n) + ",reps=" +
                          std::to_string(SMEM_REPS))
                       : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = is_smem
                        ? (static_cast<uint64_t>(SMEM_REPS) *
                           static_cast<uint64_t>(n))
                        : static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(rec.denom_count);
  rec.bytes_moved = is_smem
                        ? (2.0 * static_cast<double>(SMEM_REPS) *
                           static_cast<double>(bytes))
                        : (2.0 * static_cast<double>(bytes));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem
                  ? ("in-SMEM/LDS vec4 compute (grid=1, block=" +
                     std::to_string(threads) + ", 64 reps, clock64)")
                  : (use_vec4 ? "int4 vectorized grid-stride; pure INT32 CUDA Core"
                              : "scalar grid-stride; pure INT32 CUDA Core");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
