// ============================================================================
// File: cw28_rs_enc.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 28_ReedSolomon_encode (UINT8):
//         Systematic RS(15, 11) encoder over GF(16) (poly x^4 + x + 1 = 0x13).
//     Links directly against
//         app/case_world/28_ReedSolomon_encode/cw28_ReedSolomon_encode.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void ReedSolomon_encode(const uint8_t* msg, uint8_t* code);
}

static constexpr int CW_RS_N = 15;
static constexpr int CW_RS_K = 11;

static __constant__ uint8_t d_gf16_exp[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 1, 2};

static __constant__ uint8_t d_gf16_log[16] = {
    255, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12};

__device__ __forceinline__ uint8_t d_gf16_mul(uint8_t a, uint8_t b) {
  if (!a || !b) return 0;
  return d_gf16_exp[d_gf16_log[a] + d_gf16_log[b]];
}

__device__ __forceinline__ uint8_t d_gf16_div(uint8_t a, uint8_t b) {
  if (!a) return 0;
  return d_gf16_exp[(d_gf16_log[a] + 15 - d_gf16_log[b]) % 15];
}

__global__ void cw28_rs_enc_kernel(const uint8_t* __restrict__ msg_all,
                                   uint8_t* __restrict__ code_all, int batch,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int b = tid; b < batch; b += stride) {
    const uint8_t* msg = msg_all + static_cast<size_t>(b) * CW_RS_K;
    uint8_t* code = code_all + static_cast<size_t>(b) * CW_RS_N;

    uint8_t M[4][5];
    for (int i = 0; i < CW_RS_K; ++i) {
      code[i] = msg[i];
    }
    for (int t = 0; t < 4; ++t) {
      code[CW_RS_K + t] = 0;
    }

    for (int r = 0; r < 4; ++r) {
      uint8_t a = d_gf16_exp[r + 1];
      uint8_t x = 1;
      uint8_t rhs = 0;
      for (int i = 0; i < CW_RS_K; ++i) {
        rhs ^= d_gf16_mul(msg[i], x);
        x = d_gf16_mul(x, a);
      }
      for (int t = 0; t < 4; ++t) {
        M[r][t] = x;
        x = d_gf16_mul(x, a);
      }
      M[r][4] = rhs;
    }

    for (int col = 0; col < 4; ++col) {
      int piv = col;
      for (int row = col; row < 4; ++row) {
        if (M[row][col]) {
          piv = row;
          break;
        }
      }
      if (!M[piv][col]) continue;
      if (piv != col) {
        for (int t = col; t < 5; ++t) {
          uint8_t tmp = M[col][t];
          M[col][t] = M[piv][t];
          M[piv][t] = tmp;
        }
      }
      uint8_t inv = d_gf16_div(1, M[col][col]);
      for (int t = col; t < 5; ++t) {
        M[col][t] = d_gf16_mul(M[col][t], inv);
      }
      for (int row = 0; row < 4; ++row) {
        if (row == col || !M[row][col]) continue;
        uint8_t f = M[row][col];
        for (int t = col; t < 5; ++t) {
          M[row][t] ^= d_gf16_mul(f, M[col][t]);
        }
      }
    }

    for (int t = 0; t < 4; ++t) {
      code[CW_RS_K + t] = M[t][4];
    }
  }
}

static constexpr int CW28_SMEM_THREADS = 512;
static constexpr int CW28_SMEM_BATCH = 512;
static constexpr int CW28_SMEM_REPS = 64;

__device__ __forceinline__ uint8_t cw28_sm_gf16_mul(const uint8_t* s_exp,
                                                    const uint8_t* s_log,
                                                    uint8_t a, uint8_t b) {
  if (!a || !b) return 0;
  return s_exp[s_log[a] + s_log[b]];
}

__device__ __forceinline__ uint8_t cw28_sm_gf16_div(const uint8_t* s_exp,
                                                    const uint8_t* s_log,
                                                    uint8_t a, uint8_t b) {
  if (!a) return 0;
  return s_exp[(s_log[a] + 15 - s_log[b]) % 15];
}

__global__ void cw28_rs_enc_smem_kernel(const uint8_t* __restrict__ msg_all,
                                        uint8_t* __restrict__ code_all,
                                        uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 11*512 (5.5KB) + 15*512 (7.5KB) + 48B ~= 13.1KB <= 48KB
  __shared__ uint8_t s_msg[CW_RS_K][CW28_SMEM_BATCH];
  __shared__ uint8_t s_code[CW_RS_N][CW28_SMEM_BATCH];
  __shared__ uint8_t s_exp[32];
  __shared__ uint8_t s_log[16];

  const int tid = threadIdx.x;
  if (tid < 32) s_exp[tid] = d_gf16_exp[tid];
  if (tid < 16) s_log[tid] = d_gf16_log[tid];
  const uint8_t* g_msg = msg_all + static_cast<size_t>(tid) * CW_RS_K;
  for (int i = 0; i < CW_RS_K; ++i) {
    s_msg[i][tid] = g_msg[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW28_SMEM_REPS; ++rep) {
    uint8_t perturb =
        (rep < CW28_SMEM_REPS - 1) ? static_cast<uint8_t>((rep + 1) & 0x0Fu) : 0u;
    uint8_t msg[CW_RS_K];
#pragma unroll
    for (int i = 0; i < CW_RS_K; ++i) {
      msg[i] = s_msg[i][tid] ^ perturb;
      s_code[i][tid] = msg[i];
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      s_code[CW_RS_K + t][tid] = 0;
    }

    uint8_t M[4][5];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint8_t a = s_exp[r + 1];
      uint8_t x = 1;
      uint8_t rhs = 0;
#pragma unroll
      for (int i = 0; i < CW_RS_K; ++i) {
        rhs ^= cw28_sm_gf16_mul(s_exp, s_log, msg[i], x);
        x = cw28_sm_gf16_mul(s_exp, s_log, x, a);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        M[r][t] = x;
        x = cw28_sm_gf16_mul(s_exp, s_log, x, a);
      }
      M[r][4] = rhs;
    }

    for (int col = 0; col < 4; ++col) {
      int piv = col;
      for (int row = col; row < 4; ++row) {
        if (M[row][col]) {
          piv = row;
          break;
        }
      }
      if (!M[piv][col]) continue;
      if (piv != col) {
        for (int t = col; t < 5; ++t) {
          uint8_t tmp = M[col][t];
          M[col][t] = M[piv][t];
          M[piv][t] = tmp;
        }
      }
      uint8_t inv = cw28_sm_gf16_div(s_exp, s_log, 1, M[col][col]);
      for (int t = col; t < 5; ++t) {
        M[col][t] = cw28_sm_gf16_mul(s_exp, s_log, M[col][t], inv);
      }
      for (int row = 0; row < 4; ++row) {
        if (row != col && M[row][col]) {
          uint8_t f = M[row][col];
          for (int t = col; t < 5; ++t) {
            M[row][t] ^= cw28_sm_gf16_mul(s_exp, s_log, f, M[col][t]);
          }
        }
      }
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      s_code[CW_RS_K + t][tid] = M[t][4];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  uint8_t* g_code = code_all + static_cast<size_t>(tid) * CW_RS_N;
  for (int i = 0; i < CW_RS_N; ++i) {
    g_code[i] = s_code[i][tid];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw28_rs_enc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW28_SMEM_BATCH;
    constexpr size_t msg_bytes = static_cast<size_t>(batch) * CW_RS_K;
    constexpr size_t code_bytes = static_cast<size_t>(batch) * CW_RS_N;

    std::vector<uint8_t> h_msg(msg_bytes);
    std::vector<uint8_t> h_code(code_bytes, 0);

    for (int b = 0; b < batch; ++b) {
      uint8_t* dst = h_msg.data() + static_cast<size_t>(b) * CW_RS_K;
      if (b == 0) {
        for (int i = 0; i < CW_RS_K; ++i) dst[i] = static_cast<uint8_t>(i + 1);
      } else {
        uint32_t seed = static_cast<uint32_t>(b * 2654435761u + 7u);
        for (int i = 0; i < CW_RS_K; ++i) {
          seed = seed * 1664525u + 1013904223u;
          dst[i] = static_cast<uint8_t>((seed >> 16) & 0x0Fu);
        }
      }
    }

    uint8_t *d_msg = nullptr, *d_code = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_msg, msg_bytes));
    CUDA_CHECK(cudaMalloc(&d_code, code_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_msg, h_msg.data(), msg_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw28_rs_enc_smem_kernel<<<1, CW28_SMEM_THREADS>>>(d_msg, d_code, d_cyc);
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
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_code.data(), d_code, code_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = code_bytes;
    if (cli.verify) {
      uint8_t ref_code[CW_RS_N];
      vs.mode = "full";
      vs.checked_elements = code_bytes;
      vs.mismatch_count = 0;
      for (int b = 0; b < batch; ++b) {
        ReedSolomon_encode(h_msg.data() + static_cast<size_t>(b) * CW_RS_K,
                           ref_code);
        const uint8_t* got = h_code.data() + static_cast<size_t>(b) * CW_RS_N;
        for (int j = 0; j < CW_RS_N; ++j) {
          if (got[j] != ref_code[j]) {
            ++vs.mismatch_count;
            double d = std::fabs(static_cast<double>(got[j]) -
                                 static_cast<double>(ref_code[j]));
            if (d > vs.max_abs_err) vs.max_abs_err = d;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_msg));
    CUDA_CHECK(cudaFree(d_code));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw28_rs_enc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint8";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",RS(15,11),reps=" +
                     std::to_string(CW28_SMEM_REPS);
    rec.denom_type = "symbol";
    rec.denom_count = static_cast<uint64_t>(CW28_SMEM_REPS) *
                      static_cast<uint64_t>(code_bytes);
    rec.flops = static_cast<double>(CW28_SMEM_REPS) * static_cast<double>(batch) * 220.0;
    rec.bytes_moved = static_cast<double>(CW28_SMEM_REPS) *
                      static_cast<double>(msg_bytes + code_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW28_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, 13.1KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
  } else if (cli.tier == "sm1") {
    batch = 4096;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 16384;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t msg_bytes = static_cast<size_t>(batch) * CW_RS_K;
  const size_t code_bytes = static_cast<size_t>(batch) * CW_RS_N;

  std::vector<uint8_t> h_msg(msg_bytes);
  std::vector<uint8_t> h_code(code_bytes, 0);

  for (int b = 0; b < batch; ++b) {
    uint8_t* dst = h_msg.data() + static_cast<size_t>(b) * CW_RS_K;
    if (b == 0) {
      for (int i = 0; i < CW_RS_K; ++i) dst[i] = static_cast<uint8_t>(i + 1);
    } else {
      uint32_t seed = static_cast<uint32_t>(b * 2654435761u + 7u);
      for (int i = 0; i < CW_RS_K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        dst[i] = static_cast<uint8_t>((seed >> 16) & 0x0Fu);
      }
    }
  }

  uint8_t *d_msg = nullptr, *d_code = nullptr;
  CUDA_CHECK(cudaMalloc(&d_msg, msg_bytes));
  CUDA_CHECK(cudaMalloc(&d_code, code_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_msg, h_msg.data(), msg_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw28_rs_enc_kernel<<<blocks, threads>>>(d_msg, d_code, batch, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_code.data(), d_code, code_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = code_bytes;
  if (cli.verify) {
    const int check_batch = (batch < 64) ? batch : 64;
    uint8_t ref_code[CW_RS_N];
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch) * CW_RS_N;
    vs.mismatch_count = 0;
    for (int b = 0; b < check_batch; ++b) {
      ReedSolomon_encode(h_msg.data() + static_cast<size_t>(b) * CW_RS_K,
                         ref_code);
      const uint8_t* got = h_code.data() + static_cast<size_t>(b) * CW_RS_N;
      for (int j = 0; j < CW_RS_N; ++j) {
        if (got[j] != ref_code[j]) {
          ++vs.mismatch_count;
          double d = std::fabs(static_cast<double>(got[j]) -
                               static_cast<double>(ref_code[j]));
          if (d > vs.max_abs_err) vs.max_abs_err = d;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_msg));
  CUDA_CHECK(cudaFree(d_code));

  BenchRecord rec;
  rec.case_id = "cw28_rs_enc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint8";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",RS(15,11)";
  rec.denom_type = "symbol";
  rec.denom_count = static_cast<uint64_t>(code_bytes);
  rec.flops = static_cast<double>(batch) * 220.0;
  rec.bytes_moved = static_cast<double>(msg_bytes + code_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-codeword batched GF(16) RS(15,11) encode";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
