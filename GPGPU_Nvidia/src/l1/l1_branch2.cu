// ============================================================================
// File: app/gpu/l1/l1_branch2.cu
// Description:
//     CUDA benchmark for L1 Branch2 (zero run-length encoding with trailing zero):
//       Consecutive zeros -> (cnt, 0); each non-zero v -> (1, v); flush tail zeros.
//     Links directly against app/l1/4_branch2/l1_branch2.c (-DL1_REFERENCE_ONLY).
//
//     Supports 2 implementations (--impl):
//       - cuda_core       : Single-sequence block-parallel chunked scan RLE
//                           (1 block, 256 threads, single-kernel latency mode)
//       - cuda_core_batch : Batch-parallel independent sequences (1 thread per
//                           sequence across all SMs, throughput mode)
// Revision: 2026-12-02, Codex: honor the SMEM block size at fixed workload.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int l1_branch2(const uint32_t* input, uint32_t* output, int in_len);
}

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int NUM_WARPS = BLOCK_THREADS / 32;

__device__ __forceinline__ int warp_inclusive_max(int val) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int other = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off && other > val) val = other;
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

// Single-kernel, 1-block 256-thread parallel chunked zero-RLE for one sequence.
__global__ void l1_branch2_single_kernel(const uint32_t* __restrict__ input,
                                         uint32_t* __restrict__ output,
                                         int* __restrict__ out_len_ptr, int n,
                                         uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  __shared__ uint32_t s_val[BLOCK_THREADS];
  __shared__ int s_warp_max[NUM_WARPS];
  __shared__ int s_warp_sum[NUM_WARPS];
  __shared__ uint32_t s_carry_zeros;
  __shared__ int s_out_pos;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  if (tid == 0) {
    s_carry_zeros = 0u;
    s_out_pos = 0;
  }
  __syncthreads();

  for (int base = 0; base < n; base += BLOCK_THREADS) {
    const int chunk_len =
        (n - base < BLOCK_THREADS) ? (n - base) : BLOCK_THREADS;
    const bool active = (tid < chunk_len);
    const uint32_t v = active ? input[base + tid] : 0u;
    s_val[tid] = v;
    __syncthreads();

    // 1) Inclusive max scan of nearest non-zero index within this chunk (-1 if none).
    int local_nz = (active && v != 0u) ? tid : -1;
    int wmax = warp_inclusive_max(local_nz);
    if (lane == 31) s_warp_max[wid] = wmax;
    __syncthreads();

    if (wid == 0) {
      int wm = (lane < NUM_WARPS) ? s_warp_max[lane] : -1;
      wm = warp_inclusive_max(wm);
      if (lane < NUM_WARPS) s_warp_max[lane] = wm;
    }
    __syncthreads();

    int prev_warp_max = (wid > 0) ? s_warp_max[wid - 1] : -1;
    int last_nz = (wmax > prev_warp_max) ? wmax : prev_warp_max;

    // 2) Decide if this position terminates an emitted pair: (1, v) or (cnt, 0).
    bool is_nz = active && (v != 0u);
    bool is_zero_end = false;
    if (active && v == 0u) {
      if (tid + 1 < chunk_len) {
        is_zero_end = (s_val[tid + 1] != 0u);
      } else {
        // Last element of this chunk: flush iff end-of-sequence or next chunk starts non-zero.
        if (base + chunk_len >= n) {
          is_zero_end = true;
        } else {
          is_zero_end = (input[base + chunk_len] != 0u);
        }
      }
    }

    int emit_flag = (is_nz || is_zero_end) ? 1 : 0;

    // 3) Block-wide inclusive sum of emit_flag -> exclusive output pair slot.
    int wsum = warp_inclusive_sum(emit_flag);
    if (lane == 31) s_warp_sum[wid] = wsum;
    __syncthreads();

    if (wid == 0) {
      int ws = (lane < NUM_WARPS) ? s_warp_sum[lane] : 0;
      ws = warp_inclusive_sum(ws);
      if (lane < NUM_WARPS) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    int prev_warp_sum = (wid > 0) ? s_warp_sum[wid - 1] : 0;
    int incl_emit = prev_warp_sum + wsum;
    int excl_emit = incl_emit - emit_flag;

    if (is_nz) {
      int dst = s_out_pos + excl_emit * 2;
      output[dst] = 1u;
      output[dst + 1] = v;
    } else if (is_zero_end) {
      uint32_t run_cnt =
          (last_nz == -1) ? (s_carry_zeros + static_cast<uint32_t>(tid + 1))
                          : static_cast<uint32_t>(tid - last_nz);
      int dst = s_out_pos + excl_emit * 2;
      output[dst] = run_cnt;
      output[dst + 1] = 0u;
    }

    // 4) Update carry-over zeros and output cursor from the last active thread.
    __syncthreads();
    if (tid == chunk_len - 1) {
      s_out_pos += incl_emit * 2;
      if (v != 0u || is_zero_end) {
        s_carry_zeros = 0u;
      } else if (last_nz == -1) {
        s_carry_zeros += static_cast<uint32_t>(chunk_len);
      } else {
        s_carry_zeros = static_cast<uint32_t>((chunk_len - 1) - last_nz);
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *out_len_ptr = s_out_pos;
  }
}

// Batch throughput kernel: Warp-per-sequence coalesced bitmask RLE (zero bank
// conflict, zero __syncthreads(), 100% coalesced global reads & uint2 writes).
__global__ void l1_branch2_batch_kernel(const uint32_t* __restrict__ input,
                                        uint32_t* __restrict__ output,
                                        int* __restrict__ out_lens, int batch,
                                        int seq_len, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp_id = tid >> 5;
  const int total_warps = (gridDim.x * blockDim.x) >> 5;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  const size_t out_stride = static_cast<size_t>(seq_len) * 2;

  for (int b = warp_id; b < batch; b += total_warps) {
    const uint32_t* in_row = input + static_cast<size_t>(b) * seq_len;
    uint32_t* out_row = output + static_cast<size_t>(b) * out_stride;
    int out_pos = 0;
    uint32_t carry_zeros = 0u;

    for (int base = 0; base < seq_len; base += 32) {
      const int chunk_len = (seq_len - base < 32) ? (seq_len - base) : 32;
      const bool active = (lane < chunk_len);
      const uint32_t v = active ? in_row[base + lane] : 0u;
      const uint32_t nz = __ballot_sync(0xffffffffu, active && (v != 0u));
      const bool flush_tail =
          (base + chunk_len >= seq_len) ? true : (in_row[base + chunk_len] != 0u);
      const uint32_t active_mask =
          (chunk_len == 32) ? 0xffffffffu : ((1u << chunk_len) - 1u);
      const uint32_t next_nz_mask =
          (nz >> 1) | (flush_tail ? (1u << (chunk_len - 1)) : 0u);
      const uint32_t emit = nz | ((~nz) & active_mask & next_nz_mask);

      if (((emit >> lane) & 1u) != 0u) {
        const int slot = __popc(emit & lane_lt_mask);
        uint32_t w0;
        if (v != 0u) {
          w0 = 1u;
        } else {
          const uint32_t prev_nz = nz & lane_lt_mask;
          w0 = (prev_nz == 0u)
                   ? (carry_zeros + static_cast<uint32_t>(lane + 1))
                   : static_cast<uint32_t>(lane - (31 - __clz(prev_nz)));
        }
        reinterpret_cast<uint2*>(out_row)[(out_pos >> 1) + slot] = make_uint2(w0, v);
      }

      out_pos += __popc(emit) * 2;
      if (flush_tail) {
        carry_zeros = 0u;
      } else if (nz == 0u) {
        carry_zeros += static_cast<uint32_t>(chunk_len);
      } else {
        carry_zeros = static_cast<uint32_t>((chunk_len - 1) - (31 - __clz(nz)));
      }
    }
    if (lane == 0) {
      out_lens[b] = out_pos;
    }
  }
}

constexpr int SMEM_REPS = 64;
constexpr int SMEM_SINGLE_MAX_N = 2048;
constexpr int SMEM_BATCH_MAX_B = BLOCK_THREADS;
constexpr int SMEM_BATCH_MAX_L = 16;

// Single-sequence in-SMEM/LDS RLE: one input per lane in a block-wide scan.
__global__ void l1_branch2_single_smem_kernel(const uint32_t* __restrict__ input,
                                              uint32_t* __restrict__ output,
                                              int* __restrict__ out_len_ptr,
                                              int n, int reps,
                                              uint64_t* __restrict__ d_cyc) {
  __shared__ uint32_t s_in[SMEM_SINGLE_MAX_N];
  __shared__ uint32_t s_out[SMEM_SINGLE_MAX_N * 2];
  // A block has at most 32 complete 32-lane warps.
  __shared__ int s_warp_max[32];
  __shared__ int s_warp_sum[32];
  __shared__ uint32_t s_carry_zeros;
  __shared__ int s_out_pos;

  const int block_threads = blockDim.x;
  const int num_warps = block_threads / 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  for (int i = tid; i < n; i += block_threads) {
    s_in[i] = input[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    if (tid == 0) {
      s_carry_zeros = 0u;
      s_out_pos = 0;
    }
    __syncthreads();

    for (int base = 0; base < n; base += block_threads) {
      const int chunk_len =
          (n - base < block_threads) ? (n - base) : block_threads;
      const bool active = (tid < chunk_len);
      const uint32_t v = active ? s_in[base + tid] : 0u;

      int local_nz = (active && v != 0u) ? tid : -1;
      int wmax = warp_inclusive_max(local_nz);
      if (lane == 31) s_warp_max[wid] = wmax;
      __syncthreads();

      if (wid == 0) {
        int wm = (lane < num_warps) ? s_warp_max[lane] : -1;
        wm = warp_inclusive_max(wm);
        if (lane < num_warps) s_warp_max[lane] = wm;
      }
      __syncthreads();

      int prev_warp_max = (wid > 0) ? s_warp_max[wid - 1] : -1;
      int last_nz = (wmax > prev_warp_max) ? wmax : prev_warp_max;

      bool is_nz = active && (v != 0u);
      bool is_zero_end = false;
      if (active && v == 0u) {
        if (tid + 1 < chunk_len) {
          is_zero_end = (s_in[base + tid + 1] != 0u);
        } else if (base + chunk_len >= n) {
          is_zero_end = true;
        } else {
          is_zero_end = (s_in[base + chunk_len] != 0u);
        }
      }

      int emit_flag = (is_nz || is_zero_end) ? 1 : 0;

      int wsum = warp_inclusive_sum(emit_flag);
      if (lane == 31) s_warp_sum[wid] = wsum;
      __syncthreads();

      if (wid == 0) {
        int ws = (lane < num_warps) ? s_warp_sum[lane] : 0;
        ws = warp_inclusive_sum(ws);
        if (lane < num_warps) s_warp_sum[lane] = ws;
      }
      __syncthreads();

      int prev_warp_sum = (wid > 0) ? s_warp_sum[wid - 1] : 0;
      int incl_emit = prev_warp_sum + wsum;
      int excl_emit = incl_emit - emit_flag;

      if (is_nz) {
        int dst = s_out_pos + excl_emit * 2;
        s_out[dst] = 1u;
        s_out[dst + 1] = v;
      } else if (is_zero_end) {
        uint32_t run_cnt =
            (last_nz == -1) ? (s_carry_zeros + static_cast<uint32_t>(tid + 1))
                            : static_cast<uint32_t>(tid - last_nz);
        int dst = s_out_pos + excl_emit * 2;
        s_out[dst] = run_cnt;
        s_out[dst + 1] = 0u;
      }

      __syncthreads();
      if (tid == chunk_len - 1) {
        s_out_pos += incl_emit * 2;
        if (v != 0u || is_zero_end) {
          s_carry_zeros = 0u;
        } else if (last_nz == -1) {
          s_carry_zeros += static_cast<uint32_t>(chunk_len);
        } else {
          s_carry_zeros = static_cast<uint32_t>((chunk_len - 1) - last_nz);
        }
      }
      __syncthreads();
    }
    asm volatile("" ::: "memory");
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
    *out_len_ptr = s_out_pos;
  }

  int final_out_len = s_out_pos;
  for (int i = tid; i < final_out_len; i += block_threads) {
    output[i] = s_out[i];
  }
}

// Batch in-SMEM/LDS pure compute RLE kernel:
// Sub-warp (16 lanes = 1 sequence, 1 warp = 2 sequences) bitmask RLE using
// __ballot_sync + __popc + __clz + uint2 stores (16KB in + 32KB out = 48KB).
__global__ void l1_branch2_batch_smem_kernel(const uint32_t* __restrict__ input,
                                             uint32_t* __restrict__ output,
                                             int* __restrict__ out_lens,
                                             int batch, int seq_len, int reps,
                                             uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ uint32_t s_in[SMEM_BATCH_MAX_B * SMEM_BATCH_MAX_L];
  alignas(16) __shared__ uint2 s_out2[SMEM_BATCH_MAX_B * SMEM_BATCH_MAX_L];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int total_in = batch * seq_len;

  if (seq_len == SMEM_BATCH_MAX_L && (bdim & 31) == 0) {
    for (int idx = tid; idx < total_in; idx += bdim) {
      s_in[idx] = input[idx];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int num_warps = bdim >> 5;
    const int half = lane >> 4;
    const int pos = lane & 15;
    const uint32_t pos_lt_mask = (1u << pos) - 1u;
    const int bank_bias = half << 3;  // shift half=1 slots by +8 mod 16 -> 0 bank conflict!

    uint64_t t0 = 0;
    if (tid == 0) t0 = static_cast<uint64_t>(clock64());
    __syncthreads();

    // First (reps - 1) iterations: completely branchless inner compute, zero rep checks.
#pragma unroll 1
    for (int r = 0; r < reps - 1; ++r) {
      for (int seq_base = wid * 2; seq_base < batch; seq_base += num_warps * 2) {
        int seq = seq_base + half;
        uint32_t v = s_in[seq * SMEM_BATCH_MAX_L + pos];
        uint32_t nz_all = __ballot_sync(0xffffffffu, v != 0u);
        uint32_t nz16 = (half == 0) ? (nz_all & 0xffffu) : (nz_all >> 16);
        uint32_t emit16 =
            nz16 | ((~nz16 & 0xffffu) & ((nz16 >> 1) | 0x8000u));
        if (((emit16 >> pos) & 1u) != 0u) {
          int slot = __popc(emit16 & pos_lt_mask);
          uint32_t prev_nz = nz16 & pos_lt_mask;
          uint32_t run_cnt = static_cast<uint32_t>(pos + 1) -
                             (32u - static_cast<uint32_t>(__clz(prev_nz)));
          uint32_t w0 = (v != 0u) ? 1u : run_cnt;
          s_out2[seq * SMEM_BATCH_MAX_L + ((slot + bank_bias) & 15)] =
              make_uint2(w0, v);
        }
      }
      asm volatile("" ::: "memory");
    }
    // Final repetition: also record each sequence's output length in s_in[seq * 16].
    for (int seq_base = wid * 2; seq_base < batch; seq_base += num_warps * 2) {
      int seq = seq_base + half;
      uint32_t v = s_in[seq * SMEM_BATCH_MAX_L + pos];
      uint32_t nz_all = __ballot_sync(0xffffffffu, v != 0u);
      uint32_t nz16 = (half == 0) ? (nz_all & 0xffffu) : (nz_all >> 16);
      uint32_t emit16 =
          nz16 | ((~nz16 & 0xffffu) & ((nz16 >> 1) | 0x8000u));
      if (((emit16 >> pos) & 1u) != 0u) {
        int slot = __popc(emit16 & pos_lt_mask);
        uint32_t prev_nz = nz16 & pos_lt_mask;
        uint32_t run_cnt = static_cast<uint32_t>(pos + 1) -
                           (32u - static_cast<uint32_t>(__clz(prev_nz)));
        uint32_t w0 = (v != 0u) ? 1u : run_cnt;
        s_out2[seq * SMEM_BATCH_MAX_L + ((slot + bank_bias) & 15)] =
            make_uint2(w0, v);
      }
      if (pos == 0) {
        s_in[seq * SMEM_BATCH_MAX_L] = static_cast<uint32_t>(__popc(emit16) << 1);
      }
    }
    asm volatile("" ::: "memory");

    __syncthreads();
    if (tid == 0) {
      d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
    }

    for (int seq_base = wid * 2; seq_base < batch; seq_base += num_warps * 2) {
      int seq = seq_base + half;
      int olen = static_cast<int>(s_in[seq * SMEM_BATCH_MAX_L]);
      if (pos == 0) out_lens[seq] = olen;
      int pairs = olen >> 1;
      if (pos < pairs) {
        uint2 pair = s_out2[seq * SMEM_BATCH_MAX_L + ((pos + bank_bias) & 15)];
        size_t base_out = static_cast<size_t>(seq) * (SMEM_BATCH_MAX_L * 2) + pos * 2;
        output[base_out] = pair.x;
        output[base_out + 1] = pair.y;
      }
    }
    return;
  }

  // Fallback for non-16 seq_len or non-warp-multiple block sizes.
  uint32_t* s_out = reinterpret_cast<uint32_t*>(s_out2);
  for (int seq = tid; seq < batch; seq += bdim) {
    const uint32_t* in_row = input + static_cast<size_t>(seq) * seq_len;
    for (int i = 0; i < seq_len; ++i) {
      s_in[i * SMEM_BATCH_MAX_B + seq] = in_row[i];
    }
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  for (int seq = tid; seq < batch; seq += bdim) {
    int out_len = 0;
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      out_len = 0;
      uint32_t cnt = 0u;
      for (int i = 0; i < seq_len; ++i) {
        uint32_t value = s_in[i * SMEM_BATCH_MAX_B + seq];
        if (value == 0u) {
          cnt++;
        } else {
          if (cnt != 0u) {
            s_out[out_len * SMEM_BATCH_MAX_B + seq] = cnt;
            ++out_len;
            s_out[out_len * SMEM_BATCH_MAX_B + seq] = 0u;
            ++out_len;
            cnt = 0u;
          }
          s_out[out_len * SMEM_BATCH_MAX_B + seq] = 1u;
          ++out_len;
          s_out[out_len * SMEM_BATCH_MAX_B + seq] = value;
          ++out_len;
        }
      }
      if (cnt != 0u) {
        s_out[out_len * SMEM_BATCH_MAX_B + seq] = cnt;
        ++out_len;
        s_out[out_len * SMEM_BATCH_MAX_B + seq] = 0u;
        ++out_len;
      }
      asm volatile("" ::: "memory");
    }
    s_in[seq] = static_cast<uint32_t>(out_len);
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int seq = tid; seq < batch; seq += bdim) {
    const int out_len = static_cast<int>(s_in[seq]);
    const size_t out_stride = static_cast<size_t>(seq_len) * 2;
    uint32_t* out_row = output + static_cast<size_t>(seq) * out_stride;
    for (int j = 0; j < out_len; ++j) {
      out_row[j] = s_out[j * SMEM_BATCH_MAX_B + seq];
    }
    out_lens[seq] = out_len;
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

  int batch = 1;
  int seq_len = 16;
  int default_grid_cap = 0;

  if (cli.impl == "cuda_core") {
    batch = 1;
    default_grid_cap = 1;
    if (cli.tier == "upu") {
      seq_len = 16;
    } else if (cli.tier == "smem") {
      seq_len = SMEM_SINGLE_MAX_N;
    } else if (cli.tier == "sm1") {
      seq_len = 65536;
    } else if (cli.tier == "full") {
      seq_len = 4194304;  // 4M single sequence (block-parallel chunked)
    } else {
      seq_len = (n_ov > 0) ? n_ov : 65536;
    }
  } else {
    if (cli.tier == "upu") {
      batch = 1;
      seq_len = 16;
    } else if (cli.tier == "smem") {
      batch = SMEM_BATCH_MAX_B;
      seq_len = SMEM_BATCH_MAX_L;
      default_grid_cap = 1;
    } else if (cli.tier == "sm1") {
      batch = 1024;
      seq_len = 256;
      default_grid_cap = 1;
    } else if (cli.tier == "full") {
      batch = 65536;
      seq_len = 256;  // 16,777,216 total inputs across all SMs
    } else {
      batch = (batch_ov > 0) ? batch_ov : 4096;
      seq_len = (n_ov > 0) ? n_ov : 256;
    }
  }
  if (n_ov > 0) seq_len = n_ov;
  if (batch_ov > 0 && cli.impl == "cuda_core_batch") batch = batch_ov;
  if (cli.tier == "smem") {
    if (cli.impl == "cuda_core" && seq_len > SMEM_SINGLE_MAX_N) {
      std::fprintf(stderr,
                   "--n %d exceeds SMEM_SINGLE_MAX_N (%d) for --tier smem\n",
                   seq_len, SMEM_SINGLE_MAX_N);
      return 1;
    }
    if (cli.impl == "cuda_core_batch" &&
        (batch > SMEM_BATCH_MAX_B || seq_len > SMEM_BATCH_MAX_L)) {
      std::fprintf(
          stderr,
          "--batch %d / --n %d exceeds SMEM batch limits (%d / %d) for --tier smem\n",
          batch, seq_len, SMEM_BATCH_MAX_B, SMEM_BATCH_MAX_L);
      return 1;
    }
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const bool is_smem = (cli.tier == "smem");
  int threads = (is_smem && cli.impl == "cuda_core_batch") ? 1024 : BLOCK_THREADS;
  if (is_smem && cli.block_size != 0) {
    threads = cli.block_size;
    if (threads < 1 || threads > 1024 ||
        (cli.impl == "cuda_core" && threads % 32 != 0)) {
      std::fprintf(stderr, "SMEM block size must be 1..1024. "
                           "The single-sequence scan requires complete 32-thread warps.\n");
      return 1;
    }
  }

  const size_t total_in = static_cast<size_t>(batch) * seq_len;
  const size_t out_cap_per_seq = static_cast<size_t>(seq_len) * 2;
  const size_t total_out_cap = static_cast<size_t>(batch) * out_cap_per_seq;

  std::vector<uint32_t> h_in(total_in, 0u);
  const uint32_t upu_pat[16] = {0, 0, 7, 0, 9, 9, 0, 0, 0, 1, 2, 0, 3, 4, 0, 0};
  for (int b = 0; b < batch; ++b) {
    uint32_t* row = h_in.data() + static_cast<size_t>(b) * seq_len;
    if (batch == 1 && seq_len == 16) {
      for (int i = 0; i < 16; ++i) row[i] = upu_pat[i];
    } else {
      // Deterministic mix of zero runs (including cross-chunk and tail zeros) and non-zeros.
      for (int i = 0; i < seq_len; ++i) {
        if (i >= seq_len - 3) {
          row[i] = 0u;  // ensure trailing zeros
        } else {
          uint32_t key = static_cast<uint32_t>((i + b * 7) % 16);
          row[i] = upu_pat[key];
        }
      }
    }
  }

  uint32_t *d_in = nullptr, *d_out = nullptr;
  int* d_out_lens = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, total_in * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, total_out_cap * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_out_lens, static_cast<size_t>(batch) * sizeof(int)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total_in * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
  });

  int blocks = 1;
  if (!is_smem && cli.impl == "cuda_core_batch") {
    threads = (cli.block_size > 0) ? cli.block_size : 256;
    if (threads < 32) threads = 32;
    int warps_per_block = threads / 32;
    blocks = (batch + warps_per_block - 1) / warps_per_block;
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
      if (cli.impl == "cuda_core") {
        l1_branch2_single_smem_kernel<<<1, threads>>>(
            d_in, d_out, d_out_lens, seq_len, SMEM_REPS, d_cyc);
      } else {
        l1_branch2_batch_smem_kernel<<<1, threads>>>(
            d_in, d_out, d_out_lens, batch, seq_len, SMEM_REPS, d_cyc);
      }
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
      if (cli.impl == "cuda_core") {
        l1_branch2_single_kernel<<<1, BLOCK_THREADS>>>(d_in, d_out, d_out_lens,
                                                       seq_len, sm_hits);
      } else {
        l1_branch2_batch_kernel<<<blocks, threads>>>(d_in, d_out, d_out_lens,
                                                     batch, seq_len, sm_hits);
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

  std::vector<int> h_out_lens(batch, 0);
  std::vector<uint32_t> h_out(total_out_cap, 0u);
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out_lens.data(), d_out_lens,
                          static_cast<size_t>(batch) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_out_cap * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
  });

  uint64_t total_actual_out_words = 0;
  for (int b = 0; b < batch; ++b) {
    total_actual_out_words += static_cast<uint64_t>(h_out_lens[b]);
  }

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(total_actual_out_words);
  if (cli.verify) {
    std::vector<uint32_t> ref_row(out_cap_per_seq, 0u);
    vs.mode = "full";
    for (int b = 0; b < batch; ++b) {
      int ref_len = l1_branch2(h_in.data() + static_cast<size_t>(b) * seq_len,
                               ref_row.data(), seq_len);
      if (ref_len != h_out_lens[b]) {
        ++vs.mismatch_count;
      } else {
        const uint32_t* got = h_out.data() + static_cast<size_t>(b) * out_cap_per_seq;
        vs.checked_elements += static_cast<size_t>(ref_len);
        for (int i = 0; i < ref_len; ++i) {
          if (got[i] != ref_row[i]) {
            ++vs.mismatch_count;
          }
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
  rec.case_id = "l1_branch2";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc =
      (batch == 1)
          ? ("N=" + std::to_string(seq_len) + ",out=" +
             std::to_string(total_actual_out_words) +
             (is_smem ? (",reps=" + std::to_string(SMEM_REPS)) : ""))
          : ("B=" + std::to_string(batch) + ",L=" + std::to_string(seq_len) +
             (is_smem ? (",reps=" + std::to_string(SMEM_REPS)) : ""));
  rec.denom_type = "input";
  rec.denom_count = is_smem
                        ? (static_cast<uint64_t>(SMEM_REPS) *
                           static_cast<uint64_t>(total_in))
                        : static_cast<uint64_t>(total_in);
  rec.flops = static_cast<double>(rec.denom_count);
  rec.bytes_moved =
      (is_smem ? static_cast<double>(SMEM_REPS) : 1.0) *
      static_cast<double>(total_in + total_actual_out_words) * sizeof(uint32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes =
      is_smem
          ? ((cli.impl == "cuda_core")
                 ? "in-SMEM/LDS single-seq chunked scan RLE (1 block, 64 reps, clock64)"
                 : "in-SMEM/LDS 256-seq transposed batch RLE (1 block, 64 reps, clock64)")
          : ((cli.impl == "cuda_core")
                 ? "single-sequence 256-thread block-parallel chunked scan RLE (latency mode; exact tail zero)"
                 : "batch-parallel independent RLE sequences, 1 thread/seq (throughput mode; exact tail zero)");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
