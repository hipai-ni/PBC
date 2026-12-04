// ============================================================================
// File: backends/gpu_nv/case_world/cw03_relu.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw03 ReLU: y[i] = (x[i] > 0) ? x[i] : 0
//     (signed int32).
//     Links directly against app/case_world/03_relu/cw03_l1_relu.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void relu(const int32_t* x, int32_t* y, int n);
}

__global__ void cw03_relu_scalar_kernel(const int32_t* __restrict__ x,
                                        int32_t* __restrict__ y, int n,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    int32_t v = x[i];
    y[i] = (v > 0) ? v : 0;
  }
}

__global__ void cw03_relu_vec4_kernel(const int4* __restrict__ x4,
                                      int4* __restrict__ y4, int n4,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    int4 a = x4[i];
    int4 y;
    y.x = (a.x > 0) ? a.x : 0;
    y.y = (a.y > 0) ? a.y : 0;
    y.z = (a.z > 0) ? a.z : 0;
    y.w = (a.w > 0) ? a.w : 0;
    y4[i] = y;
  }
}

static constexpr int SMEM_MAX_N = 4096;
static constexpr int SMEM_THREADS = 1024;
static constexpr int SMEM_REPS = 64;

__global__ void cw03_relu_smem_kernel(const int32_t* __restrict__ x,
                                      int32_t* __restrict__ y, int n, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  // 4096*4 (16 KB) + 4096*4 (16 KB) = 32 KB (< 48 KB SMEM / 64 KB LDS)
  alignas(16) __shared__ int32_t s_x[SMEM_MAX_N];
  alignas(16) __shared__ int32_t s_y[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_x[i] = x[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const int4* __restrict__ s_x4 = reinterpret_cast<const int4*>(s_x);
    int4* __restrict__ s_y4 = reinterpret_cast<int4*>(s_y);
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      uint32_t delta = static_cast<uint32_t>(reps - 1 - r);
      for (int i = tid; i < n4; i += bdim) {
        int4 a = s_x4[i];
        int32_t v0 = static_cast<int32_t>(static_cast<uint32_t>(a.x) + delta);
        int32_t v1 = static_cast<int32_t>(static_cast<uint32_t>(a.y) + delta);
        int32_t v2 = static_cast<int32_t>(static_cast<uint32_t>(a.z) + delta);
        int32_t v3 = static_cast<int32_t>(static_cast<uint32_t>(a.w) + delta);
        s_y4[i] = make_int4(v0 > 0 ? v0 : 0, v1 > 0 ? v1 : 0,
                            v2 > 0 ? v2 : 0, v3 > 0 ? v3 : 0);
      }
      asm volatile("" ::: "memory");
    }
  } else {
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      uint32_t delta = static_cast<uint32_t>(reps - 1 - r);
      for (int i = tid; i < n; i += bdim) {
        int32_t v = static_cast<int32_t>(static_cast<uint32_t>(s_x[i]) + delta);
        s_y[i] = (v > 0) ? v : 0;
      }
      asm volatile("" ::: "memory");
    }
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    y[i] = s_y[i];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw03_relu (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "smem") {
    n = SMEM_MAX_N;
    default_grid_cap = 1;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 elements (1 MB in + 1 MB out) on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 23;  // 8,388,608 elements (32 MB in + 32 MB out)
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  const bool is_smem = (cli.tier == "smem");
  if (is_smem && n > SMEM_MAX_N) {
    std::fprintf(stderr, "--n %d exceeds SMEM_MAX_N (%d) for --tier smem\n", n,
                 SMEM_MAX_N);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_x(n), h_y(n, 0);
  if (n >= 5) {
    h_x[0] = INT32_MIN;
    h_x[1] = -1;
    h_x[2] = 0;
    h_x[3] = 1;
    h_x[4] = INT32_MAX;
  }
  for (int i = (n >= 5 ? 5 : 0); i < n; ++i) {
    h_x[i] = (i % 2 == 0) ? ((i & 0xFFFF) * 17 + 1) : -((i & 0xFFFF) * 13 + 1);
  }

  int32_t *d_x = nullptr, *d_y = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
  });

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

  int active_sms = 1;
  double smem_hw_cycles = 0.0;
  TimingStats timing;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    auto launch_smem = [&]() {
      cw03_relu_smem_kernel<<<1, threads>>>(d_x, d_y, n, SMEM_REPS, d_cyc);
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
        cw03_relu_vec4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const int4*>(d_x), reinterpret_cast<int4*>(d_y),
            n / 4, sm_hits);
      } else {
        cw03_relu_scalar_kernel<<<blocks, threads>>>(d_x, d_y, n, sm_hits);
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
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<int32_t> h_ref(n, 0);
    relu(h_x.data(), h_ref.data(), n);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    for (int i = 0; i < n; ++i) {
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
  rec.case_id = "cw03_relu";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = is_smem
                       ? ("N=" + std::to_string(n) + ",reps=" +
                          std::to_string(SMEM_REPS))
                       : ("N=" + std::to_string(n));
  rec.denom_type = "item";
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
                  ? "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, clock64)"
                  : (use_vec4 ? "int4 vectorized grid-stride; signed INT32 ReLU"
                              : "scalar grid-stride; signed INT32 ReLU");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
