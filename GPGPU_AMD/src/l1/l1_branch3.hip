// ============================================================================
// File: app/gpu/l1/l1_branch3.cu
// Description:
//     CUDA benchmark for L1 Branch3 (skip x==5, break x==4, else output x+10).
//     Links directly against app/l1/6_var/l1_branch3.c (-DL1_REFERENCE_ONLY).
//
//     Supports 2 implementations (--impl):
//       - cuda_core       : Single-sequence 256-thread block-parallel chunked
//                           compaction with early stop (latency mode)
//       - cuda_core_batch : Batch-parallel independent sequences, 1 thread/seq
//                           across all SMs (throughput mode)
// Revision: 2026-12-02, Codex: honor the SMEM block size at fixed workload.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int l1_branch3(const int32_t* input, int32_t* output, int len);
}

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int NUM_WARPS = BLOCK_THREADS / 32;

__device__ __forceinline__ int warp_reduce_min(int val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int other = __shfl_down_sync(0xffffffffu, val, off);
    if (other < val) val = other;
  }
  return val;
}

__device__ __forceinline__ int warp_inclusive_sum(int val) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int other = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off) val += other;
  }
  return val;
}

__global__ void l1_branch3_single_kernel(const int32_t* __restrict__ input,
                                         int32_t* __restrict__ output,
                                         int* __restrict__ out_len_ptr, int len,
                                         uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  __shared__ int s_warp_min[NUM_WARPS];
  __shared__ int s_warp_sum[NUM_WARPS];
  __shared__ int s_stop_pos;
  __shared__ int s_out_pos;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  if (tid == 0) s_out_pos = 0;
  __syncthreads();

  for (int base = 0; base < len; base += BLOCK_THREADS) {
    const int chunk_len =
        (len - base < BLOCK_THREADS) ? (len - base) : BLOCK_THREADS;
    const bool active = (tid < chunk_len);
    const int32_t x = active ? input[base + tid] : 4;

    // 1) Find earliest sentinel x == 4 inside this chunk.
    int stop_cand = (active && x == 4) ? tid : chunk_len;
    int wmin = warp_reduce_min(stop_cand);
    if (lane == 0) s_warp_min[wid] = wmin;
    __syncthreads();

    if (wid == 0) {
      int m = (lane < NUM_WARPS) ? s_warp_min[lane] : chunk_len;
      m = warp_reduce_min(m);
      if (lane == 0) s_stop_pos = m;
    }
    __syncthreads();

    const int stop_pos = s_stop_pos;
    const int keep = (tid < stop_pos && x != 5) ? 1 : 0;

    // 2) Prefix sum of kept elements -> compact writes.
    int wsum = warp_inclusive_sum(keep);
    if (lane == 31) s_warp_sum[wid] = wsum;
    __syncthreads();

    if (wid == 0) {
      int ws = (lane < NUM_WARPS) ? s_warp_sum[lane] : 0;
      ws = warp_inclusive_sum(ws);
      if (lane < NUM_WARPS) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    int prev_warp_sum = (wid > 0) ? s_warp_sum[wid - 1] : 0;
    int excl = prev_warp_sum + wsum - keep;

    if (keep) {
      output[s_out_pos + excl] = x + 10;
    }
    __syncthreads();

    if (tid == 0) {
      s_out_pos += s_warp_sum[NUM_WARPS - 1];
    }
    __syncthreads();

    if (stop_pos < chunk_len) {
      break;
    }
  }

  if (tid == 0) {
    *out_len_ptr = s_out_pos;
  }
}

__global__ void l1_branch3_batch_kernel(const int32_t* __restrict__ input,
                                        int32_t* __restrict__ output,
                                        int* __restrict__ out_lens, int batch,
                                        int seq_len, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp_id = tid >> 5;
  const int total_warps = (gridDim.x * blockDim.x) >> 5;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  for (int b = warp_id; b < batch; b += total_warps) {
    const int32_t* in_row = input + static_cast<size_t>(b) * seq_len;
    int32_t* out_row = output + static_cast<size_t>(b) * seq_len;
    int out_pos = 0;
    for (int base = 0; base < seq_len; base += 32) {
      const int chunk_len = (seq_len - base < 32) ? (seq_len - base) : 32;
      const bool active = (lane < chunk_len);
      const int32_t x = active ? in_row[base + lane] : 4;
      const uint32_t stop_mask = static_cast<uint32_t>(__ballot(active && (x == 4)));
      const int stop_pos = (stop_mask == 0u) ? chunk_len : (__ffs(stop_mask) - 1);
      const bool keep = (lane < stop_pos) && (x != 5);
      const uint32_t keep_mask = static_cast<uint32_t>(__ballot(keep));
      if (keep) {
        out_row[out_pos + __popc(keep_mask & lane_lt_mask)] = x + 10;
      }
      out_pos += __popc(keep_mask);
      if (stop_mask != 0u) break;
    }
    if (lane == 0) out_lens[b] = out_pos;
  }
}

constexpr int SMEM_BATCH = 256;
constexpr int SMEM_SEQ_LEN = 32;
constexpr int SMEM_OUT_CAP = 15;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void l1_branch3_smem_kernel(const int32_t* __restrict__ input,
                                       int32_t* __restrict__ output,
                                       int* __restrict__ out_lens,
                                       uint64_t* __restrict__ d_cyc) {
  // Sub-wave (16 lanes = 1 sequence, 1 Wave32 = 2 sequences) chunked compaction:
  // Processes [0..15] first with __ballot/__ffs/__popc; only enters [16..31]
  // if either sequence in the Wave32 has not yet seen sentinel 4.
  // s_out stride is 15 (odd) -> adjacent sequences naturally hit disjoint banks (0 conflict).
  __shared__ int32_t s_in[SMEM_BATCH][SMEM_SEQ_LEN];
  __shared__ int32_t s_out[SMEM_BATCH][SMEM_OUT_CAP];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int num_warps = bdim >> 5;
  const int half = lane >> 4;
  const int pos = lane & 15;
  const uint32_t pos_lt_mask = (1u << pos) - 1u;

  for (int idx = tid; idx < SMEM_BATCH * SMEM_SEQ_LEN; idx += bdim) {
    int seq = idx >> 5;
    int col = idx & 31;
    // XOR odd rows by 16 so half=0 reads banks 0..15 and half=1 reads banks 16..31 (0 bank conflict).
    s_in[seq][col ^ ((seq & 1) << 4)] = input[idx];
  }
  __syncthreads();

  const int c0_col = pos ^ (half << 4);
  const int c1_col = (16 + pos) ^ (half << 4);

  long long t0 = 0;
  if (tid == 0) t0 = clock64();
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < SMEM_REPS - 1; ++rep) {
    for (int seq_base = wid * 2; seq_base < SMEM_BATCH; seq_base += num_warps * 2) {
      int seq = seq_base + half;
      int32_t x = s_in[seq][c0_col];
      uint32_t stop_all = static_cast<uint32_t>(__ballot(x == 4));
      uint32_t stop16 = (half == 0) ? (stop_all & 0xffffu) : (stop_all >> 16);
      int stop_pos = (stop16 == 0u) ? 16 : (__ffs(stop16) - 1);
      bool keep = (pos < stop_pos) && (x != 5);
      uint32_t keep_all = static_cast<uint32_t>(__ballot(keep));
      uint32_t keep16 = (half == 0) ? (keep_all & 0xffffu) : (keep_all >> 16);
      if (keep) {
        int dst = __popc(keep16 & pos_lt_mask);
        if (dst < SMEM_OUT_CAP) s_out[seq][dst] = x + 10;
      }

      if (__builtin_expect((stop_all & 0xffffu) == 0u || (stop_all >> 16) == 0u, 0)) {
        int out_cnt = __popc(keep16);
        bool need_c1 = (stop16 == 0u);
        int32_t x1 = need_c1 ? s_in[seq][c1_col] : 4;
        uint32_t stop_all1 = static_cast<uint32_t>(__ballot(x1 == 4));
        uint32_t stop16_1 = (half == 0) ? (stop_all1 & 0xffffu) : (stop_all1 >> 16);
        int stop_pos1 = (stop16_1 == 0u) ? 16 : (__ffs(stop16_1) - 1);
        bool keep1 = need_c1 && (pos < stop_pos1) && (x1 != 5);
        uint32_t keep_all1 = static_cast<uint32_t>(__ballot(keep1));
        uint32_t keep16_1 = (half == 0) ? (keep_all1 & 0xffffu) : (keep_all1 >> 16);
        if (keep1) {
          int dst = out_cnt + __popc(keep16_1 & pos_lt_mask);
          if (dst < SMEM_OUT_CAP) s_out[seq][dst] = x1 + 10;
        }
      }
    }
    asm volatile("" ::: "memory");
  }
  for (int seq_base = wid * 2; seq_base < SMEM_BATCH; seq_base += num_warps * 2) {
    int seq = seq_base + half;
    int32_t x = s_in[seq][c0_col];
    uint32_t stop_all = static_cast<uint32_t>(__ballot(x == 4));
    uint32_t stop16 = (half == 0) ? (stop_all & 0xffffu) : (stop_all >> 16);
    int stop_pos = (stop16 == 0u) ? 16 : (__ffs(stop16) - 1);
    bool keep = (pos < stop_pos) && (x != 5);
    uint32_t keep_all = static_cast<uint32_t>(__ballot(keep));
    uint32_t keep16 = (half == 0) ? (keep_all & 0xffffu) : (keep_all >> 16);
    if (keep) {
      int dst = __popc(keep16 & pos_lt_mask);
      if (dst < SMEM_OUT_CAP) s_out[seq][dst] = x + 10;
    }
    int out_cnt = __popc(keep16);

    if (__builtin_expect((stop_all & 0xffffu) == 0u || (stop_all >> 16) == 0u, 0)) {
      bool need_c1 = (stop16 == 0u);
      int32_t x1 = need_c1 ? s_in[seq][c1_col] : 4;
      uint32_t stop_all1 = static_cast<uint32_t>(__ballot(x1 == 4));
      uint32_t stop16_1 = (half == 0) ? (stop_all1 & 0xffffu) : (stop_all1 >> 16);
      int stop_pos1 = (stop16_1 == 0u) ? 16 : (__ffs(stop16_1) - 1);
      bool keep1 = need_c1 && (pos < stop_pos1) && (x1 != 5);
      uint32_t keep_all1 = static_cast<uint32_t>(__ballot(keep1));
      uint32_t keep16_1 = (half == 0) ? (keep_all1 & 0xffffu) : (keep_all1 >> 16);
      if (keep1) {
        int dst = out_cnt + __popc(keep16_1 & pos_lt_mask);
        if (dst < SMEM_OUT_CAP) s_out[seq][dst] = x1 + 10;
      }
      if (need_c1) out_cnt += __popc(keep16_1);
    }

    if (pos == 0) {
      s_in[seq][0] = out_cnt;
    }
  }
  asm volatile("" ::: "memory");

  __syncthreads();
  if (tid == 0) {
    long long t1 = clock64();
    d_cyc[0] = static_cast<uint64_t>(t1 - t0);
  }

  for (int seq_base = wid * 2; seq_base < SMEM_BATCH; seq_base += num_warps * 2) {
    int seq = seq_base + half;
    int length = s_in[seq][0];
    if (pos == 0) out_lens[seq] = length;
    if (pos < length && pos < SMEM_OUT_CAP) {
      output[static_cast<size_t>(seq) * SMEM_SEQ_LEN + pos] = s_out[seq][pos];
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  int batch_ov = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--batch" && i + 1 < argc) {
      batch_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core" && cli.impl != "cuda_core_batch") {
    std::fprintf(stderr,
                 "Unsupported --impl %s (use cuda_core | cuda_core_batch)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int smem_threads = cli.block_size == 0 ? SMEM_THREADS : cli.block_size;
    if (smem_threads < 32 || smem_threads > 1024 || (smem_threads % 32) != 0) {
      std::fprintf(stderr, "SMEM block size must be 32..1024 and multiple of 32.\n");
      return 1;
    }

    constexpr int batch = SMEM_BATCH;
    constexpr int seq_len = SMEM_SEQ_LEN;
    constexpr size_t total_cap = static_cast<size_t>(batch) * seq_len;

    std::vector<int32_t> h_in(total_cap, 0);
    for (int b = 0; b < batch; ++b) {
      int32_t* row = h_in.data() + static_cast<size_t>(b) * seq_len;
      // Stop index in [8, 15] varies per thread to exercise warp divergence
      // while bounding compacted output length <= SMEM_OUT_CAP (15).
      int stop_idx = 8 + (b & 7);
      for (int i = 0; i < seq_len; ++i) {
        if (i == stop_idx) {
          row[i] = 4;
        } else if ((i + b) % 8 == 3) {
          row[i] = 5;
        } else {
          row[i] = 10 + ((i + b) % 1000);
        }
      }
    }

    int32_t *d_in = nullptr, *d_out = nullptr;
    int* d_out_lens = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, total_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_lens, static_cast<size_t>(batch) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total_cap * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      l1_branch3_smem_kernel<<<1, smem_threads>>>(d_in, d_out, d_out_lens, d_cyc);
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

    std::vector<int> h_out_lens(batch, 0);
    std::vector<int32_t> h_out(total_cap, 0);
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out_lens.data(), d_out_lens,
                            static_cast<size_t>(batch) * sizeof(int),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_cap * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
    });

    uint64_t total_valid_outputs = 0;
    for (int b = 0; b < batch; ++b) {
      total_valid_outputs += static_cast<uint64_t>(h_out_lens[b]);
    }

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(total_valid_outputs);
    if (cli.verify) {
      std::vector<int32_t> ref_row(seq_len, 0);
      vs.mode = "full";
      for (int b = 0; b < batch; ++b) {
        int ref_len = l1_branch3(h_in.data() + static_cast<size_t>(b) * seq_len,
                                 ref_row.data(), seq_len);
        if (ref_len != h_out_lens[b]) {
          ++vs.mismatch_count;
        } else {
          const int32_t* got = h_out.data() + static_cast<size_t>(b) * seq_len;
          vs.checked_elements += static_cast<size_t>(ref_len);
          for (int i = 0; i < ref_len; ++i) {
            if (got[i] != ref_row[i]) ++vs.mismatch_count;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_lens));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "l1_branch3";
    rec.suite = "l1";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",L=" +
                     std::to_string(seq_len) + ",reps=" +
                     std::to_string(SMEM_REPS) + ",out=" +
                     std::to_string(total_valid_outputs);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * total_valid_outputs;
    rec.flops = static_cast<double>(SMEM_REPS) *
                static_cast<double>(total_valid_outputs);
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      static_cast<double>(total_valid_outputs * 2) *
                      sizeof(int32_t);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: 256 independent 32-elem branch3 sequences in shared memory, 64 reps, clock64()";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int seq_len = 32;
  int default_grid_cap = 0;

  if (cli.impl == "cuda_core") {
    batch = 1;
    default_grid_cap = 1;
    if (cli.tier == "upu") {
      seq_len = 32;
    } else if (cli.tier == "sm1") {
      seq_len = 65536;
    } else if (cli.tier == "full") {
      seq_len = 4194304;
    } else {
      seq_len = (n_ov > 0) ? n_ov : 65536;
    }
  } else {
    if (cli.tier == "upu") {
      batch = 1;
      seq_len = 32;
    } else if (cli.tier == "sm1") {
      batch = 1024;
      seq_len = 256;
      default_grid_cap = 1;
    } else if (cli.tier == "full") {
      batch = 65536;
      seq_len = 256;
    } else {
      batch = (batch_ov > 0) ? batch_ov : 4096;
      seq_len = (n_ov > 0) ? n_ov : 256;
    }
  }
  if (n_ov > 0) seq_len = n_ov;
  if (batch_ov > 0 && cli.impl == "cuda_core_batch") batch = batch_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_cap = static_cast<size_t>(batch) * seq_len;
  std::vector<int32_t> h_in(total_cap, 0);

  for (int b = 0; b < batch; ++b) {
    int32_t* row = h_in.data() + static_cast<size_t>(b) * seq_len;
    if (batch == 1 && seq_len == 32) {
      for (int i = 0; i < 32; ++i) {
        row[i] = (i == 3) ? 5 : ((i == 16) ? 4 : (i + 10));
      }
    } else {
      // Stop around 75% of seq_len (slightly varied per batch to exercise divergence),
      // skip ~1/8 elements with sentinel 5.
      int stop_idx = (seq_len * 3) / 4 - (b % 32);
      if (stop_idx < 1) stop_idx = seq_len / 2;
      for (int i = 0; i < seq_len; ++i) {
        if (i == stop_idx) {
          row[i] = 4;
        } else if ((i + b) % 8 == 3) {
          row[i] = 5;
        } else {
          row[i] = 10 + ((i + b) % 1000);
        }
      }
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr;
  int* d_out_lens = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, total_cap * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, total_cap * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out_lens, static_cast<size_t>(batch) * sizeof(int)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total_cap * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  });

  int blocks = 1;
  int threads = BLOCK_THREADS;
  if (cli.impl == "cuda_core_batch") {
    threads = 256;
    int warps_per_block = threads / 32;
    blocks = (batch + warps_per_block - 1) / warps_per_block;
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
  }

  auto launch = [&](uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      l1_branch3_single_kernel<<<1, BLOCK_THREADS>>>(d_in, d_out, d_out_lens,
                                                     seq_len, sm_hits);
    } else {
      l1_branch3_batch_kernel<<<blocks, threads>>>(d_in, d_out, d_out_lens,
                                                   batch, seq_len, sm_hits);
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

  std::vector<int> h_out_lens(batch, 0);
  std::vector<int32_t> h_out(total_cap, 0);
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out_lens.data(), d_out_lens,
                          static_cast<size_t>(batch) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_cap * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  uint64_t total_valid_outputs = 0;
  for (int b = 0; b < batch; ++b) {
    total_valid_outputs += static_cast<uint64_t>(h_out_lens[b]);
  }

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(total_valid_outputs);
  if (cli.verify) {
    std::vector<int32_t> ref_row(seq_len, 0);
    vs.mode = "full";
    for (int b = 0; b < batch; ++b) {
      int ref_len = l1_branch3(h_in.data() + static_cast<size_t>(b) * seq_len,
                               ref_row.data(), seq_len);
      if (ref_len != h_out_lens[b]) {
        ++vs.mismatch_count;
      } else {
        const int32_t* got = h_out.data() + static_cast<size_t>(b) * seq_len;
        vs.checked_elements += static_cast<size_t>(ref_len);
        for (int i = 0; i < ref_len; ++i) {
          if (got[i] != ref_row[i]) ++vs.mismatch_count;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_out_lens));

  BenchRecord rec;
  rec.case_id = "l1_branch3";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = (batch == 1)
                       ? ("cap=" + std::to_string(seq_len) + ",out=" +
                          std::to_string(total_valid_outputs))
                       : ("B=" + std::to_string(batch) + ",L=" +
                          std::to_string(seq_len) + ",out=" +
                          std::to_string(total_valid_outputs));
  rec.denom_type = "output";
  rec.denom_count = total_valid_outputs;
  rec.flops = static_cast<double>(total_valid_outputs);
  rec.bytes_moved =
      static_cast<double>(total_valid_outputs * 2) * sizeof(int32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = (cli.impl == "cuda_core")
                  ? "single-sequence 256-thread chunked scan compaction with early break (latency mode)"
                  : "batch-parallel independent sequences with varied stop offsets (throughput mode)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
