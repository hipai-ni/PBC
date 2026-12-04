// ============================================================================
// File: app/gpu/l1/l1_dep.cu
// Description:
//     CUDA benchmark for L1 Dep (strict loop-carried recurrence mod 2^32):
//       tmp = x + y; output[i] = tmp; x = y; y = tmp;
//     Links directly against app/l1/7_dep/l1_dep.c (-DL1_REFERENCE_ONLY).
//
//     Supports 2 implementations (--impl):
//       - cuda_core       : Single-sequence strict serial kernel (1 thread on 1 SM,
//                           honestly exposes GPU serial latency)
//       - cuda_core_batch : Batch-parallel independent recurrences (1 thread/seq,
//                           4-step unrolled uint4 stores, throughput mode)
// Revision: 2026-12-02, Codex: honor the SMEM block size at fixed workload.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void l1_dep(uint32_t* output, int len, uint32_t init0, uint32_t init1);
}

namespace {

__global__ void l1_dep_single_kernel(uint32_t* __restrict__ output, int len,
                                     uint32_t init0, uint32_t init1,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint32_t x = init0;
    uint32_t y = init1;
    int i = 0;
    if ((len & 3) == 0) {
      uint4* out4 = reinterpret_cast<uint4*>(output);
      int n4 = len >> 2;
      for (int k = 0; k < n4; ++k) {
        uint32_t t0 = x + y;
        x = y;
        y = t0;
        uint32_t t1 = x + y;
        x = y;
        y = t1;
        uint32_t t2 = x + y;
        x = y;
        y = t2;
        uint32_t t3 = x + y;
        x = y;
        y = t3;
        out4[k] = make_uint4(t0, t1, t2, t3);
      }
      return;
    }
    for (; i < len; ++i) {
      uint32_t tmp = x + y;
      output[i] = tmp;
      x = y;
      y = tmp;
    }
  }
}

__global__ void l1_dep_batch_kernel(uint32_t* __restrict__ output, int batch,
                                    int seq_len, uint32_t base_init0,
                                    uint32_t base_init1, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  // Coalesced shared-memory staging fast path (blockDim.x == 256, seq_len % 16 == 0):
  // Eliminates 1024-byte uncoalesced global write stride by staging 16-element tiles
  // in SMEM and flushing 100%-coalesced 128-bit STG.128 stores per sequence.
  if (bdim == 256 && (seq_len & 15) == 0 && (batch & 255) == 0) {
    alignas(16) __shared__ uint4 s_tile[256][4];  // 16KB
    const int seq_len4 = seq_len >> 2;
    uint4* __restrict__ out4 = reinterpret_cast<uint4*>(output);
    const int lane4 = tid & 3;     // 0..3 -> 4 uint4s (64B) of one row
    const int row_g = tid >> 2;    // 0..63 -> 64 rows written per pass

    for (int b_base = blockIdx.x * 256; b_base < batch; b_base += gridDim.x * 256) {
      int b = b_base + tid;
      uint32_t x = base_init0 + static_cast<uint32_t>(b);
      uint32_t y = base_init1 + static_cast<uint32_t>(b * 3);

      for (int k0 = 0; k0 < seq_len4; k0 += 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t t0 = x + y;
          uint32_t t1 = y + t0;
          uint32_t t2 = t0 + t1;
          uint32_t t3 = t1 + t2;
          x = t2;
          y = t3;
          s_tile[tid][j] = make_uint4(t0, t1, t2, t3);
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < 4; ++p) {
          int local_r = p * 64 + row_g;
          out4[static_cast<size_t>(b_base + local_r) * seq_len4 + k0 + lane4] =
              s_tile[local_r][lane4];
        }
        __syncthreads();
      }
    }
    return;
  }

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  const bool vec4 = ((seq_len & 3) == 0);

  for (int b = idx; b < batch; b += stride) {
    uint32_t x = base_init0 + static_cast<uint32_t>(b);
    uint32_t y = base_init1 + static_cast<uint32_t>(b * 3);
    uint32_t* row = output + static_cast<size_t>(b) * seq_len;
    if (vec4) {
      uint4* row4 = reinterpret_cast<uint4*>(row);
      int n4 = seq_len >> 2;
      for (int k = 0; k < n4; ++k) {
        uint32_t t0 = x + y;
        x = y;
        y = t0;
        uint32_t t1 = x + y;
        x = y;
        y = t1;
        uint32_t t2 = x + y;
        x = y;
        y = t2;
        uint32_t t3 = x + y;
        x = y;
        y = t3;
        row4[k] = make_uint4(t0, t1, t2, t3);
      }
    } else {
      for (int i = 0; i < seq_len; ++i) {
        uint32_t tmp = x + y;
        row[i] = tmp;
        x = y;
        y = tmp;
      }
    }
  }
}

constexpr int SMEM_BATCH = 256;
constexpr int SMEM_SEQ_LEN = 32;
constexpr int SMEM_REPS = 64;

__global__ void l1_dep_smem_kernel(uint32_t* __restrict__ output,
                                   uint32_t* __restrict__ d_sink,
                                   uint32_t base_init0, uint32_t base_init1,
                                   uint64_t* __restrict__ d_cyc) {
  // 128-bit vectorized transposed layout [SMEM_SEQ_LEN/4][SMEM_BATCH]:
  // thread seq writes 4 consecutive recurrence outputs via a single STS.128
  // with stride-16B across lanes -> zero bank conflicts, 4x fewer LSU stores.
  alignas(16) __shared__ uint4 s_out4[SMEM_SEQ_LEN / 4][SMEM_BATCH];
  __shared__ uint32_t s_sink[SMEM_BATCH];

  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  __syncthreads();

  long long t0 = 0;
  if (tid == 0) t0 = clock64();
  __syncthreads();

  if (stride == 128) {
    // Interleave 2 independent sequences per thread to hide 4-cycle IADD3 latency.
    const int seq0 = tid;
    const int seq1 = tid + 128;
    const uint32_t orig_x0 = base_init0 + static_cast<uint32_t>(seq0);
    const uint32_t orig_y0 = base_init1 + static_cast<uint32_t>(seq0 * 3);
    const uint32_t orig_x1 = base_init0 + static_cast<uint32_t>(seq1);
    const uint32_t orig_y1 = base_init1 + static_cast<uint32_t>(seq1 * 3);
    uint32_t last0 = 0u, last1 = 0u;
    uint32_t acc0 = 0u, acc1 = 0u;
#pragma unroll 1
    for (int rep = 0; rep < SMEM_REPS; ++rep) {
      uint32_t p0 = (rep < SMEM_REPS - 1) ? (last0 + static_cast<uint32_t>(rep)) : 0u;
      uint32_t p1 = (rep < SMEM_REPS - 1) ? (last1 + static_cast<uint32_t>(rep)) : 0u;
      uint32_t x0 = orig_x0 + p0, y0 = orig_y0 ^ p0;
      uint32_t x1 = orig_x1 + p1, y1 = orig_y1 ^ p1;
#pragma unroll
      for (int k = 0; k < SMEM_SEQ_LEN / 4; ++k) {
        uint32_t a0 = x0 + y0; uint32_t b0 = x1 + y1;
        uint32_t a1 = y0 + a0; uint32_t b1 = y1 + b0;
        uint32_t a2 = a0 + a1; uint32_t b2 = b0 + b1;
        uint32_t a3 = a1 + a2; uint32_t b3 = b1 + b2;
        x0 = a2; y0 = a3;
        x1 = b2; y1 = b3;
        s_out4[k][seq0] = make_uint4(a0, a1, a2, a3);
        s_out4[k][seq1] = make_uint4(b0, b1, b2, b3);
      }
      last0 = y0;
      last1 = y1;
      if (rep < SMEM_REPS - 1) {
        acc0 ^= y0;
        acc1 ^= y1;
      }
      asm volatile("" ::: "memory");
    }
    s_sink[seq0] = acc0;
    s_sink[seq1] = acc1;
  } else {
    for (int seq = tid; seq < SMEM_BATCH; seq += stride) {
      const uint32_t orig_x = base_init0 + static_cast<uint32_t>(seq);
      const uint32_t orig_y = base_init1 + static_cast<uint32_t>(seq * 3);
      uint32_t last_v = 0u;
      uint32_t acc_sink = 0u;
#pragma unroll 1
      for (int rep = 0; rep < SMEM_REPS; ++rep) {
        uint32_t perturb =
            (rep < SMEM_REPS - 1)
                ? (last_v + static_cast<uint32_t>(rep))
                : 0u;
        uint32_t x = orig_x + perturb;
        uint32_t y = orig_y ^ perturb;
#pragma unroll
        for (int k = 0; k < SMEM_SEQ_LEN / 4; ++k) {
          uint32_t t0 = x + y;
          uint32_t t1 = y + t0;
          uint32_t t2 = t0 + t1;
          uint32_t t3 = t1 + t2;
          x = t2;
          y = t3;
          s_out4[k][seq] = make_uint4(t0, t1, t2, t3);
        }
        last_v = y;
        if (rep < SMEM_REPS - 1) {
          acc_sink ^= y;
        }
        asm volatile("" ::: "memory");
      }
      s_sink[seq] = acc_sink;
    }
  }

  __syncthreads();
  if (tid == 0) {
    long long t1 = clock64();
    d_cyc[0] = static_cast<uint64_t>(t1 - t0);
  }

  for (int seq = tid; seq < SMEM_BATCH; seq += stride) {
    uint4* g_row4 = reinterpret_cast<uint4*>(output + static_cast<size_t>(seq) * SMEM_SEQ_LEN);
    for (int k = 0; k < SMEM_SEQ_LEN / 4; ++k) {
      g_row4[k] = s_out4[k][seq];
    }
    if (d_sink != nullptr) {
      d_sink[seq] = s_sink[seq];
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  int batch_ov = -1;
  uint32_t init0 = 1u;
  uint32_t init1 = 1u;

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
    const int smem_threads = cli.block_size == 0 ? SMEM_BATCH : cli.block_size;
    if (smem_threads < 1 || smem_threads > 1024) {
      std::fprintf(stderr, "SMEM block size must be 1..1024.\n");
      return 1;
    }

    constexpr int batch = SMEM_BATCH;
    constexpr int seq_len = SMEM_SEQ_LEN;
    constexpr size_t total_out = static_cast<size_t>(batch) * seq_len;

    uint32_t* d_out = nullptr;
    uint32_t* d_sink = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, total_out * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sink, static_cast<size_t>(batch) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    auto launch_smem = [&]() {
      l1_dep_smem_kernel<<<1, smem_threads>>>(d_out, d_sink, init0, init1, d_cyc);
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
    timing.h2d_us = 0.0;

    std::vector<uint32_t> h_out(total_out, 0u);
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_out * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_out;
    if (cli.verify) {
      std::vector<uint32_t> ref_row(seq_len, 0u);
      vs.mode = "full";
      for (int b = 0; b < batch; ++b) {
        uint32_t s0 = init0 + static_cast<uint32_t>(b);
        uint32_t s1 = init1 + static_cast<uint32_t>(b * 3);
        l1_dep(ref_row.data(), seq_len, s0, s1);
        const uint32_t* got = h_out.data() + static_cast<size_t>(b) * seq_len;
        vs.checked_elements += static_cast<size_t>(seq_len);
        for (int i = 0; i < seq_len; ++i) {
          if (got[i] != ref_row[i]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "l1_dep";
    rec.suite = "l1";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",L=" +
                     std::to_string(seq_len) + ",reps=" +
                     std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count =
        static_cast<uint64_t>(SMEM_REPS) * static_cast<uint64_t>(total_out);
    rec.flops = static_cast<double>(SMEM_REPS) * static_cast<double>(total_out);
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      static_cast<double>(total_out) * sizeof(uint32_t);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: 256 independent 32-step strict recurrences in shared memory, 64 reps (perturbed 63 + exact 1), clock64()";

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
      seq_len = 1048576;  // 1M strict sequential steps on 1 thread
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
      seq_len = 256;  // 16,777,216 total outputs across all SMs
    } else {
      batch = (batch_ov > 0) ? batch_ov : 4096;
      seq_len = (n_ov > 0) ? n_ov : 256;
    }
  }
  if (n_ov > 0) seq_len = n_ov;
  if (batch_ov > 0 && cli.impl == "cuda_core_batch") batch = batch_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_out = static_cast<size_t>(batch) * seq_len;
  uint32_t* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, total_out * sizeof(uint32_t)));

  int blocks = 1;
  int threads = 1;
  if (cli.impl == "cuda_core_batch") {
    threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
    if (threads < 32) threads = 32;
    blocks = (batch + threads - 1) / threads;
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
  }

  auto launch = [&](uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      l1_dep_single_kernel<<<1, 1>>>(d_out, seq_len, init0, init1, sm_hits);
    } else {
      l1_dep_batch_kernel<<<blocks, threads>>>(d_out, batch, seq_len, init0,
                                               init1, sm_hits);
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
  timing.h2d_us = 0.0;

  std::vector<uint32_t> h_out(total_out, 0u);
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_out * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_out;
  if (cli.verify) {
    std::vector<uint32_t> ref_row(seq_len, 0u);
    vs.mode = "full";
    for (int b = 0; b < batch; ++b) {
      uint32_t s0 = init0 + static_cast<uint32_t>(b);
      uint32_t s1 = init1 + static_cast<uint32_t>(b * 3);
      l1_dep(ref_row.data(), seq_len, s0, s1);
      const uint32_t* got = h_out.data() + static_cast<size_t>(b) * seq_len;
      vs.checked_elements += static_cast<size_t>(seq_len);
      for (int i = 0; i < seq_len; ++i) {
        if (got[i] != ref_row[i]) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "l1_dep";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = (batch == 1)
                       ? ("N=" + std::to_string(seq_len))
                       : ("B=" + std::to_string(batch) + ",L=" +
                          std::to_string(seq_len));
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total_out);
  rec.flops = static_cast<double>(total_out);
  rec.bytes_moved = static_cast<double>(total_out) * sizeof(uint32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = (cli.impl == "cuda_core")
                  ? "strict single-thread serial recurrence (1 block x 1 thread, latency mode)"
                  : "batch-parallel independent recurrences, 4-step unrolled uint4 store (throughput mode)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
