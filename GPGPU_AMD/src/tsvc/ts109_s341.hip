// ============================================================================
// File: ts109_s341.cu
// Description:
//     GPU benchmark for TSVC ts109_s341 (pack positive values):
//       j = -1; for (i=0..n-1) if (b[i] > 0) a[++j] = b[i];
//     Supports 2 implementations (--impl):
//       - cuda_core       : Single-sequence order-preserving stream compaction
//       - cuda_core_batch : Batch of independent 32-elem sequences (1 warp/seq)
//     Links against ref_c/tsvc/ts109_s341.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts109_s341_fp32(float* a, float* b, int n);
}

namespace {

constexpr int SMEM_SINGLE_N = 4096;
constexpr int SMEM_SINGLE_THREADS = 512;  // 16 warps
constexpr int SMEM_SINGLE_REPS = 64;

constexpr int BATCH_SEQ_LEN = 32;
constexpr int SMEM_BATCH = 128;  // 128 * 32 = 4096 elements (32KB SMEM)
constexpr int SMEM_BATCH_THREADS = 512;
constexpr int SMEM_BATCH_REPS = 64;

// Single-sequence SMEM stream compaction using warp ballot + warp prefix sum
__global__ void ts109_s341_single_smem_kernel(const float* __restrict__ b,
                                              float* __restrict__ a,
                                              int* __restrict__ d_cnt, int n,
                                              int reps,
                                              uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_b[SMEM_SINGLE_N];
  alignas(16) __shared__ float s_a[SMEM_SINGLE_N];
  __shared__ int s_warp_cnt[32];
  __shared__ int s_warp_off[32];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = bdim >> 5;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  for (int i = tid; i < n; i += bdim) {
    s_b[i] = b[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  int final_cnt = 0;
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int base_out = 0;
    for (int chunk = 0; chunk < n; chunk += bdim) {
      int idx = chunk + tid;
      float val = (idx < n) ? s_b[idx] : 0.0f;
      int pred = (idx < n && val > 0.0f) ? 1 : 0;
      uint32_t mask = tsvc_ballot32(pred);
      int w_cnt = __popc(mask);
      int lane_off = __popc(mask & lane_lt_mask);
      if (lane == 0) s_warp_cnt[warp] = w_cnt;
      __syncthreads();

      if (warp == 0 && lane < nwarps) {
        int sum = 0;
        for (int k = 0; k < lane; ++k) sum += s_warp_cnt[k];
        s_warp_off[lane] = sum;
        if (lane == nwarps - 1) s_warp_off[nwarps] = sum + s_warp_cnt[lane];
      }
      __syncthreads();

      if (pred) {
        s_a[base_out + s_warp_off[warp] + lane_off] = val;
      }
      base_out += s_warp_off[nwarps];
      __syncthreads();
    }
    final_cnt = base_out;
    asm volatile("" ::: "memory");
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
    d_cnt[0] = final_cnt;
  }
  for (int i = tid; i < final_cnt; i += bdim) {
    a[i] = s_a[i];
  }
}

// Single-sequence full GPU: Pass 1 count per block
__global__ void ts109_s341_full_count_kernel(const float* __restrict__ b,
                                             int* __restrict__ block_counts,
                                             int n, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ int s_w[32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int idx = blockIdx.x * blockDim.x + tid;
  int pred = (idx < n && b[idx] > 0.0f) ? 1 : 0;
  uint32_t mask = tsvc_ballot32(pred);
  if (lane == 0) s_w[warp] = __popc(mask);
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    const int nw = blockDim.x >> 5;
    for (int k = 0; k < nw; ++k) sum += s_w[k];
    block_counts[blockIdx.x] = sum;
  }
}

// Pass 2: simple single-block scan of block_counts (<= 16384 blocks)
__global__ void ts109_s341_scan_blocks_kernel(const int* __restrict__ counts,
                                              int* __restrict__ offsets,
                                              int* __restrict__ total_out,
                                              int nblocks) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int acc = 0;
    for (int i = 0; i < nblocks; ++i) {
      offsets[i] = acc;
      acc += counts[i];
    }
    total_out[0] = acc;
  }
}

// Pass 3: scatter positive elements preserving exact order
__global__ void ts109_s341_full_scatter_kernel(const float* __restrict__ b,
                                               float* __restrict__ a,
                                               const int* __restrict__ offsets,
                                               int n) {
  __shared__ int s_wc[32];
  __shared__ int s_wo[32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int idx = blockIdx.x * blockDim.x + tid;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  float val = (idx < n) ? b[idx] : 0.0f;
  int pred = (idx < n && val > 0.0f) ? 1 : 0;
  uint32_t mask = tsvc_ballot32(pred);
  int lane_off = __popc(mask & lane_lt_mask);
  if (lane == 0) s_wc[warp] = __popc(mask);
  __syncthreads();
  if (warp == 0 && lane < nwarps) {
    int sum = 0;
    for (int k = 0; k < lane; ++k) sum += s_wc[k];
    s_wo[lane] = sum;
  }
  __syncthreads();
  if (pred) {
    a[offsets[blockIdx.x] + s_wo[warp] + lane_off] = val;
  }
}

// Batch SMEM: 1 warp per 32-element sequence, ZERO __syncthreads() in hot loop!
__global__ void ts109_s341_batch_smem_kernel(const float* __restrict__ b,
                                             float* __restrict__ a, int batch,
                                             int reps,
                                             uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_b[SMEM_BATCH * BATCH_SEQ_LEN];
  alignas(16) __shared__ float s_a[SMEM_BATCH * BATCH_SEQ_LEN];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int total = batch * BATCH_SEQ_LEN;
  for (int i = tid; i < total; i += bdim) {
    s_b[i] = b[i];
    s_a[i] = 0.0f;
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = bdim >> 5;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-6f;
    for (int seq = warp; seq < batch; seq += nwarps) {
      int base = seq * BATCH_SEQ_LEN;
      float val = s_b[base + lane] + p;
      int pred = (val > 0.0f) ? 1 : 0;
      uint32_t mask = tsvc_ballot32(pred);
      int pos = __popc(mask & lane_lt_mask);
      if (pred) {
        s_a[base + pos] = val;
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }
  for (int i = tid; i < total; i += bdim) {
    a[i] = s_a[i];
  }
}

// Batch full: 1 warp per 32-element sequence, coalesced global memory
__global__ void ts109_s341_batch_full_kernel(const float* __restrict__ b,
                                             float* __restrict__ a, int batch,
                                             uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = gtid & 31;
  const int gwarp = gtid >> 5;
  const int gwarps = (gridDim.x * blockDim.x) >> 5;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  for (int seq = gwarp; seq < batch; seq += gwarps) {
    int base = seq * BATCH_SEQ_LEN;
    float val = b[base + lane];
    int pred = (val > 0.0f) ? 1 : 0;
    uint32_t mask = tsvc_ballot32(pred);
    int pos = __popc(mask & lane_lt_mask);
    if (pred) {
      a[base + pos] = val;
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
    return 1;
  }
  const bool is_batch = (cli.impl == "cuda_core_batch");
  if (!is_batch && cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ts109_s341\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");

  int batch = 1;
  int n = 4096;
  if (is_batch) {
    n = BATCH_SEQ_LEN;
    batch = is_smem ? SMEM_BATCH : 131072;  // 4M elements
  } else {
    n = is_smem ? SMEM_SINGLE_N : (1 << 22);  // 4M elements
  }

  const size_t total = static_cast<size_t>(batch) * n;
  std::vector<float> h_b(total), h_a_init(total, 0.0f);
  tsvc_init_1d(h_b, 2, 2);

  float *d_b = nullptr, *d_a = nullptr;
  const size_t bytes = total * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMemset(d_a, 0, bytes));
  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
  });

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;
  int blocks = 1;
  int threads = 256;
  int packed_cnt = 0;

  if (is_batch) {
    if (is_smem) {
      threads = (cli.block_size > 0) ? cli.block_size : SMEM_BATCH_THREADS;
      uint64_t* d_cyc = nullptr;
      CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
      auto launch = [&]() {
        ts109_s341_batch_smem_kernel<<<1, threads>>>(d_b, d_a, batch,
                                                     SMEM_BATCH_REPS, d_cyc);
        CUDA_CHECK(cudaGetLastError());
      };
      timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
      CUDA_CHECK(cudaFree(d_cyc));
    } else {
      threads = (cli.block_size > 0) ? cli.block_size : 256;
      const int warps_per_blk = threads >> 5;
      blocks = (batch + warps_per_blk - 1) / warps_per_blk;
      if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
      SmProbeBuffer probe;
      probe.init(dev.total_sms);
      ts109_s341_batch_full_kernel<<<blocks, threads>>>(d_b, d_a, batch,
                                                        probe.d_hits);
      CUDA_CHECK(cudaDeviceSynchronize());
      active_sms = probe.count_active_sms(dev.total_sms);
      probe.destroy();

      auto launch = [&]() {
        ts109_s341_batch_full_kernel<<<blocks, threads>>>(d_b, d_a, batch,
                                                          nullptr);
        CUDA_CHECK(cudaGetLastError());
      };
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
  } else {
    if (is_smem) {
      threads = (cli.block_size > 0) ? cli.block_size : SMEM_SINGLE_THREADS;
      uint64_t* d_cyc = nullptr;
      int* d_cnt = nullptr;
      CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
      CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
      auto launch = [&]() {
        ts109_s341_single_smem_kernel<<<1, threads>>>(d_b, d_a, d_cnt, n,
                                                      SMEM_SINGLE_REPS, d_cyc);
        CUDA_CHECK(cudaGetLastError());
      };
      timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
      CUDA_CHECK(cudaMemcpy(&packed_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaFree(d_cyc));
      CUDA_CHECK(cudaFree(d_cnt));
    } else {
      threads = 256;
      blocks = (n + threads - 1) / threads;
      int *d_cnts = nullptr, *d_offs = nullptr, *d_tot = nullptr;
      CUDA_CHECK(cudaMalloc(&d_cnts, sizeof(int) * blocks));
      CUDA_CHECK(cudaMalloc(&d_offs, sizeof(int) * blocks));
      CUDA_CHECK(cudaMalloc(&d_tot, sizeof(int)));

      auto run_compact = [&](uint32_t* hits) {
        ts109_s341_full_count_kernel<<<blocks, threads>>>(d_b, d_cnts, n, hits);
        ts109_s341_scan_blocks_kernel<<<1, 1>>>(d_cnts, d_offs, d_tot, blocks);
        ts109_s341_full_scatter_kernel<<<blocks, threads>>>(d_b, d_a, d_offs, n);
        CUDA_CHECK(cudaGetLastError());
      };
      SmProbeBuffer probe;
      probe.init(dev.total_sms);
      run_compact(probe.d_hits);
      CUDA_CHECK(cudaDeviceSynchronize());
      active_sms = probe.count_active_sms(dev.total_sms);
      probe.destroy();

      timing = measure_kernel_us([&]() { run_compact(nullptr); }, cli.warmup,
                                 cli.iters);
      CUDA_CHECK(cudaMemcpy(&packed_cnt, d_tot, sizeof(int), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaFree(d_cnts));
      CUDA_CHECK(cudaFree(d_offs));
      CUDA_CHECK(cudaFree(d_tot));
    }
  }

  std::vector<float> h_out(total);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    if (is_batch) {
      int check_b = std::min(batch, 128);
      std::vector<float> ref_a(static_cast<size_t>(check_b) * n, 0.0f);
      for (int b = 0; b < check_b; ++b) {
        ts109_s341_fp32(ref_a.data() + static_cast<size_t>(b) * n,
                        h_b.data() + static_cast<size_t>(b) * n, n);
      }
      vs = tsvc_verify_fp32(h_out.data(), ref_a.data(), ref_a.size(), 1e-5, 1e-5);
    } else {
      std::vector<float> ref_a(n, 0.0f);
      ts109_s341_fp32(ref_a.data(), h_b.data(), n);
      int ref_cnt = 0;
      for (int i = 0; i < n; ++i) {
        if (h_b[i] > 0.0f) ref_cnt++;
      }
      vs = tsvc_verify_fp32(h_out.data(), ref_a.data(), ref_cnt, 1e-5, 1e-5);
      if (packed_cnt != ref_cnt) {
        vs.passed = false;
        vs.mismatch_count++;
      }
    }
  } else {
    vs.passed = true;
  }

  const int reps_eff = is_smem ? (is_batch ? SMEM_BATCH_REPS : SMEM_SINGLE_REPS) : 1;
  BenchRecord rec;
  rec.case_id = "ts109_s341";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_batch
                       ? ("B=" + std::to_string(batch) + ",N=" + std::to_string(n))
                       : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(total) * reps_eff;
  rec.flops = static_cast<double>(rec.denom_count);
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 1.5 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_batch ? "warp-per-seq 32-elem ballot compaction"
                       : "single-seq order-preserving ballot compaction";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_a));
  return vs.passed ? 0 : 1;
}
