// ============================================================================
// File: backends/gpu_nv/case_world/cw08_binsearch.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw08 BinSearch (signed int32 binary
//     search on a sorted ascending array, batched independent queries).
//     Links directly against app/case_world/08_BinSearch/cw08_l1_BinSearch.c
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
int32_t BinSearch(const int32_t* a, int32_t n, int32_t key);
}

__global__ void cw08_binsearch_kernel(const int32_t* __restrict__ a, int32_t n,
                                      const int32_t* __restrict__ keys,
                                      int32_t* __restrict__ out, int q,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < q; i += stride) {
    int32_t key = keys[i];
    int32_t lo = 0;
    int32_t hi = n - 1;
    int32_t ans = -1;
    while (lo <= hi) {
      int32_t mid = lo + (hi - lo) / 2;
      int32_t val = a[mid];
      if (val == key) {
        ans = mid;
        break;
      }
      if (val < key) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    out[i] = ans;
  }
}

static constexpr int SMEM_N = 4096;
static constexpr int SMEM_Q = 2048;
static constexpr int SMEM_THREADS = 512;
static constexpr int SMEM_REPS = 128;

__global__ void cw08_binsearch_smem_kernel(const int32_t* __restrict__ a,
                                           const int32_t* __restrict__ keys,
                                           int32_t* __restrict__ out, int reps,
                                           uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_a[SMEM_N];
  __shared__ int32_t s_keys[SMEM_Q];
  __shared__ int32_t s_out[SMEM_Q];

  const int tid = threadIdx.x;
  for (int i = tid; i < SMEM_N; i += SMEM_THREADS) s_a[i] = a[i];
  for (int i = tid; i < SMEM_Q; i += SMEM_THREADS) s_keys[i] = keys[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    for (int i = tid; i < SMEM_Q; i += SMEM_THREADS) {
      int32_t key = s_keys[i] + delta;
      // 12-step branchless binary search over power-of-2 sorted array (SMEM_N=4096)
      int32_t lo = 0;
#pragma unroll
      for (int32_t step = SMEM_N >> 1; step > 0; step >>= 1) {
        int32_t mid = lo + step;
        if (s_a[mid] <= key) lo = mid;
      }
      s_out[i] = (s_a[lo] == key) ? lo : -1;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_Q; i += SMEM_THREADS) out[i] = s_out[i];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int q_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--queries" && i + 1 < argc) {
      q_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw08_binsearch (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t n = SMEM_N;
    const int q = SMEM_Q;
    std::vector<int32_t> h_a(n), h_keys(q), h_out(q, -1);
    for (int32_t i = 0; i < n; ++i) h_a[i] = -n + 2 * i;
    h_a[0] = INT32_MIN;
    h_a[n - 1] = INT32_MAX;
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < q; ++i) {
      rng = rng * 1664525u + 1013904223u;
      int32_t pos = static_cast<int32_t>(rng % static_cast<uint32_t>(n));
      if ((i & 3) == 3) {
        h_keys[i] = (pos > 0 && pos < n - 1) ? (h_a[pos] + 1) : (n + 100);
      } else {
        h_keys[i] = h_a[pos];
      }
    }

    size_t a_bytes = static_cast<size_t>(n) * sizeof(int32_t);
    size_t q_bytes = static_cast<size_t>(q) * sizeof(int32_t);
    int32_t *d_a = nullptr, *d_keys = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, a_bytes));
    CUDA_CHECK(cudaMalloc(&d_keys, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_keys, h_keys.data(), q_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw08_binsearch_smem_kernel<<<1, SMEM_THREADS>>>(d_a, d_keys, d_out, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(q);
    if (cli.verify) {
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(q);
      for (int i = 0; i < q; ++i) {
        if (h_out[i] != BinSearch(h_a.data(), n, h_keys[i])) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    double log2_n = std::log2(static_cast<double>(n));
    uint64_t total_q = static_cast<uint64_t>(q) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw08_binsearch";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",Q=" + std::to_string(q) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "query";
    rec.denom_count = total_q;
    rec.flops = static_cast<double>(total_q) * log2_n * 3.0;
    rec.bytes_moved = (static_cast<double>(q_bytes * 2) +
                       static_cast<double>(q) * log2_n * sizeof(int32_t)) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident binary search (32 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 16;
  int q = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
    q = 64;
  } else if (cli.tier == "sm1") {
    n = 4096;
    q = 1 << 16;  // 65,536 queries on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 65536;
    q = 1 << 21;  // 2,097,152 queries
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : 4096;
    q = (q_override > 0) ? q_override : (1 << 18);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (q_override > 0) q = q_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_a(n);
  for (int32_t i = 0; i < n; ++i) {
    h_a[i] = -n + 2 * i;
  }
  if (n >= 2) {
    h_a[0] = INT32_MIN;
    h_a[n - 1] = INT32_MAX;
  }

  std::vector<int32_t> h_keys(q);
  std::vector<int32_t> h_out(q, -1);
  uint32_t rng = 0x12345678u;
  for (int i = 0; i < q; ++i) {
    rng = rng * 1664525u + 1013904223u;
    int32_t pos = static_cast<int32_t>(rng % static_cast<uint32_t>(n));
    if ((i & 3) == 3) {
      // Deliberate miss between adjacent elements.
      h_keys[i] = (pos > 0 && pos < n - 1) ? (h_a[pos] + 1) : (n + 100);
    } else {
      h_keys[i] = h_a[pos];
    }
  }

  size_t a_bytes = static_cast<size_t>(n) * sizeof(int32_t);
  size_t q_bytes = static_cast<size_t>(q) * sizeof(int32_t);

  int32_t *d_a = nullptr, *d_keys = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, a_bytes));
  CUDA_CHECK(cudaMalloc(&d_keys, q_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, q_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_keys, h_keys.data(), q_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (q < 256) ? ((q + 31) / 32 * 32) : 256;
  int blocks = (q + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw08_binsearch_kernel<<<blocks, threads>>>(d_a, n, d_keys, d_out, q,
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
    CUDA_CHECK(
        cudaMemcpy(h_out.data(), d_out, q_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(q);
  if (cli.verify) {
    int check_q = (q < 1024) ? q : 1024;
    vs.mode = (check_q == q) ? "full" : "sampled_first_1024";
    vs.checked_elements = static_cast<size_t>(check_q);
    for (int i = 0; i < check_q; ++i) {
      int32_t ref = BinSearch(h_a.data(), n, h_keys[i]);
      if (h_out[i] != ref) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_out[i]) -
                                static_cast<double>(ref));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_out));

  double log2_n = (n > 1) ? std::log2(static_cast<double>(n)) : 1.0;

  BenchRecord rec;
  rec.case_id = "cw08_binsearch";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",Q=" + std::to_string(q);
  rec.denom_type = "query";
  rec.denom_count = static_cast<uint64_t>(q);
  rec.flops = static_cast<double>(q) * log2_n * 3.0;
  rec.bytes_moved =
      static_cast<double>(q_bytes * 2) +
      static_cast<double>(q) * log2_n * static_cast<double>(sizeof(int32_t));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched binary search; 1 thread per query (grid-stride)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
