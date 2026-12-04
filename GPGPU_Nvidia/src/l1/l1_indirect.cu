// ============================================================================
// File: app/gpu/l1/l1_indirect.cu
// Description:
//     CUDA benchmark for L1 Indirect (range-checked histogram update):
//       if (0 <= input[i] < in_len) output[input[i]] += 1u; (uint32 wrap)
//     Links directly against app/l1/8_indirect/l1_indirect.c (-DL1_REFERENCE_ONLY)
//     checking final bin values bit-for-bit (write_values=NULL).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int l1_indirect(const int32_t* input, uint32_t* output, int in_len,
                uint32_t* write_values);
}

namespace {

__global__ void l1_indirect_kernel(const int32_t* __restrict__ input,
                                   uint32_t* __restrict__ output, int in_len,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  int32_t prev_bin = -1;
  uint32_t prev_cnt = 0u;
  for (int i = idx; i < in_len; i += stride) {
    int32_t bin = input[i];
    if (static_cast<uint32_t>(bin) < static_cast<uint32_t>(in_len)) {
      if (bin == prev_bin) {
        ++prev_cnt;
      } else {
        if (prev_cnt > 0u) atomicAdd(&output[prev_bin], prev_cnt);
        prev_bin = bin;
        prev_cnt = 1u;
      }
    }
  }
  if (prev_cnt > 0u) {
    atomicAdd(&output[prev_bin], prev_cnt);
  }
}

constexpr int SMEM_N = 4096;
constexpr int SMEM_BINS = 256;
constexpr int SMEM_COPIES = 16;  // 16 privatized copies with +1 bank padding
constexpr int SMEM_STRIDE = SMEM_BINS + 1;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void l1_indirect_smem_kernel(const int32_t* __restrict__ input,
                                        uint32_t* __restrict__ output,
                                        uint32_t* __restrict__ d_sink,
                                        uint64_t* __restrict__ d_cyc) {
  // 4096*4 (16KB) + 16*257*4 (16.1KB) + 256*4 (1KB) = 33.1KB <= 48KB
  // +1 padding places the same bin of different copies into distinct SMEM banks;
  // copy_id = ((tid >> 2) ^ (tid >> 5)) & 15 spreads both intra-warp and inter-warp hot-bin atomics.
  alignas(16) __shared__ int32_t s_in[SMEM_N];
  __shared__ uint32_t s_bins[SMEM_COPIES][SMEM_STRIDE];
  __shared__ uint32_t s_sink[SMEM_BINS];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int copy_id = ((tid >> 2) ^ (tid >> 5)) & (SMEM_COPIES - 1);
  uint32_t* my_bins = s_bins[copy_id];

  for (int i = tid; i < SMEM_N; i += bdim) {
    s_in[i] = input[i];
  }
  for (int i = tid; i < SMEM_COPIES * SMEM_BINS; i += bdim) {
    s_bins[i >> 8][i & (SMEM_BINS - 1)] = 0u;
  }
  for (int i = tid; i < SMEM_BINS; i += bdim) {
    s_sink[i] = 0u;
  }
  __syncthreads();

  long long t0 = 0;
  if (tid == 0) t0 = clock64();
  __syncthreads();

  const int4* __restrict__ s_in4 = reinterpret_cast<const int4*>(s_in);
  constexpr int SMEM_N4 = SMEM_N >> 2;
#pragma unroll 1
  for (int rep = 0; rep < SMEM_REPS; ++rep) {
    if (rep == SMEM_REPS - 1) {
      // Reduce 63-rep privatized histograms into sink (prevents DCE of first 63 reps)
      // and clear all copies so the 64th rep produces exact 1-pass histogram.
      __syncthreads();
      for (int b = tid; b < SMEM_BINS; b += bdim) {
        uint32_t sum = 0u;
#pragma unroll
        for (int c = 0; c < SMEM_COPIES; ++c) {
          sum += s_bins[c][b];
          s_bins[c][b] = 0u;
        }
        s_sink[b] = sum;
      }
      __syncthreads();
    }
    for (int i = tid; i < SMEM_N4; i += bdim) {
      int4 v = s_in4[i];
      if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(SMEM_BINS)) atomicAdd(&my_bins[v.x], 1u);
      if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(SMEM_BINS)) atomicAdd(&my_bins[v.y], 1u);
      if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(SMEM_BINS)) atomicAdd(&my_bins[v.z], 1u);
      if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(SMEM_BINS)) atomicAdd(&my_bins[v.w], 1u);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  // Final timed reduction across privatized copies into s_bins[0].
  for (int b = tid; b < SMEM_BINS; b += bdim) {
    uint32_t sum = s_bins[0][b];
#pragma unroll
    for (int c = 1; c < SMEM_COPIES; ++c) {
      sum += s_bins[c][b];
    }
    s_bins[0][b] = sum;
  }

  __syncthreads();
  if (tid == 0) {
    long long t1 = clock64();
    d_cyc[0] = static_cast<uint64_t>(t1 - t0);
  }

  for (int i = tid; i < SMEM_BINS; i += bdim) {
    output[i] = s_bins[0][i];
    if (d_sink != nullptr) {
      d_sink[i] = s_sink[i];
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for l1_indirect\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int n = SMEM_N;
    std::vector<int32_t> h_in(n, 0);
    std::vector<uint32_t> h_out_bins(n, 0u);

    uint64_t valid_updates = 0;
    for (int i = 0; i < n; ++i) {
      int mod = i & 15;
      if (mod == 3) {
        h_in[i] = -1;  // invalid negative
      } else if (mod == 11) {
        h_in[i] = n + (i & 7);  // invalid >= n
      } else if (mod == 0) {
        h_in[i] = SMEM_BINS - 1;  // hot bin
      } else {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
        h_in[i] = static_cast<int32_t>(h % static_cast<uint32_t>(SMEM_BINS));
      }
      if (h_in[i] >= 0 && h_in[i] < SMEM_BINS) ++valid_updates;
    }

    int32_t* d_in = nullptr;
    uint32_t* d_bins = nullptr;
    uint32_t* d_sink = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, static_cast<size_t>(n) * sizeof(int32_t)));
    CUDA_CHECK(
        cudaMalloc(&d_bins, static_cast<size_t>(SMEM_BINS) * sizeof(uint32_t)));
    CUDA_CHECK(
        cudaMalloc(&d_sink, static_cast<size_t>(SMEM_BINS) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(),
                            static_cast<size_t>(n) * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    });

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch_smem = [&]() {
      l1_indirect_smem_kernel<<<1, smem_threads>>>(d_in, d_bins, d_sink, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < cli.warmup; ++i) {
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
    for (int i = 0; i < runs; ++i) {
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
    size_t p95_idx =
        static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out_bins.data(), d_bins,
                            static_cast<size_t>(SMEM_BINS) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n);
    if (cli.verify) {
      std::vector<uint32_t> h_ref_bins(n, 0u);
      int ref_updates = l1_indirect(h_in.data(), h_ref_bins.data(), n, nullptr);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(n);
      if (static_cast<uint64_t>(ref_updates) != valid_updates) {
        ++vs.mismatch_count;
      }
      for (int i = 0; i < n; ++i) {
        if (h_out_bins[i] != h_ref_bins[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_bins));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "l1_indirect";
    rec.suite = "l1";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",bins=" +
                     std::to_string(SMEM_BINS) + ",reps=" +
                     std::to_string(SMEM_REPS) + ",valid=" +
                     std::to_string(valid_updates);
    rec.denom_type = "input";
    rec.denom_count =
        static_cast<uint64_t>(SMEM_REPS) * static_cast<uint64_t>(n);
    rec.flops = static_cast<double>(SMEM_REPS) *
                static_cast<double>(valid_updates);
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      (static_cast<double>(n) * 4.0 +
                       static_cast<double>(valid_updates) * 8.0);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: 4096 indices (vec4 load) + 256 bins shared-memory atomicAdd histogram (block=" +
                std::to_string(smem_threads) + "), 64 reps, clock64()";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 32;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 indices & bins on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 24;  // 16,777,216 indices & bins across all SMs
  } else if (cli.tier == "custom") {
    n = (n_ov > 0) ? n_ov : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_in(n, 0);
  std::vector<uint32_t> h_init_bins(n, 0u);
  std::vector<uint32_t> h_out_bins(n, 0u);

  uint64_t valid_updates = 0;
  if (cli.tier == "upu" && n == 32) {
    const int32_t upu_in[32] = {0, 0, 1, -1, 31, 31, 32, 2, 2, 2, 1,
                                0, 4, 4, 4,  4,  31, 3,  3, 3, 0, 1,
                                -2, 33, 2, 31, 31, 0, 4, 3, 2, 1};
    for (int i = 0; i < 32; ++i) {
      h_in[i] = upu_in[i];
      h_init_bins[i] = (i == 31) ? 0xfffffffeu : (10u + static_cast<uint32_t>(i));
      if (h_in[i] >= 0 && h_in[i] < n) ++valid_updates;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      h_init_bins[i] = (i == n - 1) ? 0xfffffffeu : (10u + static_cast<uint32_t>(i & 0xFF));
      int mod = i & 15;
      if (mod == 3) {
        h_in[i] = -1;  // invalid negative
      } else if (mod == 11) {
        h_in[i] = n + (i & 7);  // invalid >= n
      } else if (mod == 0) {
        h_in[i] = n - 1;  // hot wrap-around bin
      } else {
        // Pseudo-random scatter across [0, n) with realistic collisions.
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
        h_in[i] = static_cast<int32_t>(h % static_cast<uint32_t>(n));
      }
      if (h_in[i] >= 0 && h_in[i] < n) ++valid_updates;
    }
  }

  int32_t* d_in = nullptr;
  uint32_t* d_bins = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_bins, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bins, h_init_bins.data(), bytes,
                          cudaMemcpyHostToDevice));
  });

  const int threads = (n < 256) ? ((n + 31) / 32 * 32) : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    l1_indirect_kernel<<<blocks, threads>>>(d_in, d_bins, n, sm_hits);
    CUDA_CHECK(cudaGetLastError());
  };

  // Run one clean pass from h_init_bins for exact SM probing and verification
  // (before repeated timed iterations accumulate further in-place increments).
  SmProbeBuffer sm_probe;
  sm_probe.init(dev.total_sms);
  launch(sm_probe.d_hits);
  CUDA_CHECK(cudaDeviceSynchronize());
  int active_sms = sm_probe.count_active_sms(dev.total_sms);
  sm_probe.destroy();

  double d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out_bins.data(), d_bins, bytes,
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<uint32_t> h_ref_bins = h_init_bins;
    int ref_updates = l1_indirect(h_in.data(), h_ref_bins.data(), n, nullptr);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    if (static_cast<uint64_t>(ref_updates) != valid_updates) ++vs.mismatch_count;
    for (int i = 0; i < n; ++i) {
      if (h_out_bins[i] != h_ref_bins[i]) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  TimingStats timing =
      measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  timing.h2d_us = h2d_us;
  timing.d2h_us = d2h_us;

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_bins));

  BenchRecord rec;
  rec.case_id = "l1_indirect";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",valid=" +
                   std::to_string(valid_updates);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(valid_updates);
  // Read input[i] (4B) + atomic RMW on output[bin] (~8B per valid update)
  rec.bytes_moved =
      static_cast<double>(n) * 4.0 + static_cast<double>(valid_updates) * 8.0;
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "range-checked global atomicAdd uint32 wrap histogram; denom includes invalid indices matching UPU";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
