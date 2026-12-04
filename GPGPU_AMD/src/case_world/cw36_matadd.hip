// ============================================================================
// File: backends/gpu_nv/case_world/cw36_matadd.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 36: Flattened Matrix Add (int32).
//     C[i] = (int32_t)((uint32_t)A[i] + (uint32_t)B[i])
//     Links directly against app/case_world/36_matadd/cw36_matadd.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void matadd(const int32_t* A, const int32_t* B, int32_t* C, int32_t n);
}

__global__ void cw36_matadd_scalar_kernel(const int32_t* __restrict__ A,
                                          const int32_t* __restrict__ B,
                                          int32_t* __restrict__ C, int32_t n,
                                          uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    C[i] = static_cast<int32_t>(static_cast<uint32_t>(A[i]) +
                                static_cast<uint32_t>(B[i]));
  }
}

__global__ void cw36_matadd_vec4_kernel(const int4* __restrict__ A4,
                                        const int4* __restrict__ B4,
                                        int4* __restrict__ C4, int n4,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    int4 a = A4[i];
    int4 b = B4[i];
    int4 c;
    c.x = static_cast<int32_t>(static_cast<uint32_t>(a.x) + static_cast<uint32_t>(b.x));
    c.y = static_cast<int32_t>(static_cast<uint32_t>(a.y) + static_cast<uint32_t>(b.y));
    c.z = static_cast<int32_t>(static_cast<uint32_t>(a.z) + static_cast<uint32_t>(b.z));
    c.w = static_cast<int32_t>(static_cast<uint32_t>(a.w) + static_cast<uint32_t>(b.w));
    C4[i] = c;
  }
}

static constexpr int CW36_SMEM_THREADS = 1024;
static constexpr int CW36_SMEM_N = 3584;
static constexpr int CW36_SMEM_REPS = 64;

__global__ void cw36_matadd_smem_kernel(const int32_t* __restrict__ A,
                                        const int32_t* __restrict__ B,
                                        int32_t* __restrict__ C,
                                        uint64_t* __restrict__ d_cyc) {
  // 3584*4 * 3 = 42KB <= 48KB; int4 vec4 access = zero bank conflicts
  alignas(16) __shared__ int32_t s_a[CW36_SMEM_N];
  alignas(16) __shared__ int32_t s_b[CW36_SMEM_N];
  alignas(16) __shared__ int32_t s_c[CW36_SMEM_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < CW36_SMEM_N; i += bdim) {
    s_a[i] = A[i];
    s_b[i] = B[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int4* __restrict__ s_a4 = reinterpret_cast<const int4*>(s_a);
  const int4* __restrict__ s_b4 = reinterpret_cast<const int4*>(s_b);
  int4* __restrict__ s_c4 = reinterpret_cast<int4*>(s_c);
  constexpr int N4 = CW36_SMEM_N >> 2;

#pragma unroll 1
  for (int rep = 0; rep < CW36_SMEM_REPS; ++rep) {
    uint32_t delta = static_cast<uint32_t>(CW36_SMEM_REPS - 1 - rep);
    for (int i = tid; i < N4; i += bdim) {
      int4 a = s_a4[i];
      int4 b = s_b4[i];
      int4 c;
      c.x = static_cast<int32_t>(static_cast<uint32_t>(a.x) + static_cast<uint32_t>(b.x) + delta);
      c.y = static_cast<int32_t>(static_cast<uint32_t>(a.y) + static_cast<uint32_t>(b.y) + delta);
      c.z = static_cast<int32_t>(static_cast<uint32_t>(a.z) + static_cast<uint32_t>(b.z) + delta);
      c.w = static_cast<int32_t>(static_cast<uint32_t>(a.w) + static_cast<uint32_t>(b.w) + delta);
      s_c4[i] = c;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < CW36_SMEM_N; i += bdim) {
    C[i] = s_c[i];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw36_matadd (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int32_t n = CW36_SMEM_N;
    constexpr size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);

    std::vector<int32_t> h_A(n), h_B(n), h_C(n, 0);
    h_A[0] = INT32_MAX; h_B[0] = 1;
    h_A[1] = INT32_MIN; h_B[1] = -1;
    h_A[2] = -12345;    h_B[2] = 12345;
    for (int32_t i = 3; i < n; ++i) {
      h_A[i] = ((i & 0x3FF) - 512) * 19 + i;
      h_B[i] = ((i % 7) - 3) * 11 - (i & 0xFF);
    }

    int32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw36_matadd_smem_kernel<<<1, CW36_SMEM_THREADS>>>(d_A, d_B, d_C, d_cyc);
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
    timing.d2h_us = measure_once_us(
        [&]() { CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost)); });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n);
    if (cli.verify) {
      std::vector<int32_t> h_ref(n, 0);
      matadd(h_A.data(), h_B.data(), h_ref.data(), n);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(n);
      for (int32_t i = 0; i < n; ++i) {
        if (h_C[i] != h_ref[i]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(h_C[i]) -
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
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw36_matadd";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",reps=" + std::to_string(CW36_SMEM_REPS);
    rec.denom_type = "item";
    rec.denom_count = static_cast<uint64_t>(CW36_SMEM_REPS) * static_cast<uint64_t>(n);
    rec.flops = static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(CW36_SMEM_REPS) * 3.0 * static_cast<double>(bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW36_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, 42KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 elements on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 24;  // 16,777,216 elements (64 MB A + 64 MB B + 64 MB C)
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_A(n), h_B(n), h_C(n, 0);
  if (n >= 3) {
    h_A[0] = INT32_MAX; h_B[0] = 1;
    h_A[1] = INT32_MIN; h_B[1] = -1;
    h_A[2] = -12345;    h_B[2] = 12345;
  }
  for (int32_t i = (n >= 3 ? 3 : 0); i < n; ++i) {
    h_A[i] = ((i & 0x3FF) - 512) * 19 + i;
    h_B[i] = ((i % 7) - 3) * 11 - (i & 0xFF);
  }

  int32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  CUDA_CHECK(cudaMalloc(&d_B, bytes));
  CUDA_CHECK(cudaMalloc(&d_C, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
  });

  const bool use_vec4 = (n >= 4 && (n % 4 == 0));
  const int work_items = use_vec4 ? (n / 4) : n;
  const int threads = (work_items < 256) ? ((work_items + 31) / 32 * 32) : 256;
  int blocks = (work_items + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    if (use_vec4) {
      cw36_matadd_vec4_kernel<<<blocks, threads>>>(
          reinterpret_cast<const int4*>(d_A), reinterpret_cast<const int4*>(d_B),
          reinterpret_cast<int4*>(d_C), n / 4, sm_hits);
    } else {
      cw36_matadd_scalar_kernel<<<blocks, threads>>>(d_A, d_B, d_C, n, sm_hits);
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
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<int32_t> h_ref(n, 0);
    matadd(h_A.data(), h_B.data(), h_ref.data(), n);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    for (int32_t i = 0; i < n; ++i) {
      if (h_C[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_C[i]) -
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
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  BenchRecord rec;
  rec.case_id = "cw36_matadd";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n);
  rec.denom_type = "item";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(n);
  rec.bytes_moved = 3.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = use_vec4 ? "int4 vectorized grid-stride matadd; INT32 CUDA/HIP portable"
                       : "scalar grid-stride matadd; INT32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
