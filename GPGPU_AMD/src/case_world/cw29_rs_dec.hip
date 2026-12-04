// ============================================================================
// File: cw29_rs_dec.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 29_ReedSolomon_decode (UINT8):
//         RS(15, 11) syndrome check & single-symbol error correction over GF(16).
//     Links directly against
//         app/case_world/29_ReedSolomon_decode/29_ReedSolomon_decode.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int32_t ReedSolomon_decode(uint8_t* code);
}

static constexpr int CW_RS_N = 15;
static constexpr int CW_RS_K = 11;

static __constant__ uint8_t d_gf16_exp[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 1, 2};

static __constant__ uint8_t d_gf16_log[16] = {
    255, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12};

static const uint8_t h_gf16_exp[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 1, 2};

static const uint8_t h_gf16_log[16] = {
    255, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12};

static inline uint8_t h_gf16_mul(uint8_t a, uint8_t b) {
  if (!a || !b) return 0;
  return h_gf16_exp[h_gf16_log[a] + h_gf16_log[b]];
}

static inline uint8_t h_gf16_div(uint8_t a, uint8_t b) {
  if (!a) return 0;
  return h_gf16_exp[(h_gf16_log[a] + 15 - h_gf16_log[b]) % 15];
}

// Host helper to generate valid RS(15, 11) codewords before error injection.
static void host_rs_encode(const uint8_t* msg, uint8_t* code) {
  uint8_t M[4][5];
  std::memset(code, 0, CW_RS_N);
  std::memcpy(code, msg, CW_RS_K);

  for (int r = 0; r < 4; ++r) {
    uint8_t a = h_gf16_exp[r + 1];
    uint8_t x = 1;
    uint8_t rhs = 0;
    for (int i = 0; i < CW_RS_K; ++i) {
      rhs ^= h_gf16_mul(msg[i], x);
      x = h_gf16_mul(x, a);
    }
    for (int t = 0; t < 4; ++t) {
      M[r][t] = x;
      x = h_gf16_mul(x, a);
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
    uint8_t inv = h_gf16_div(1, M[col][col]);
    for (int t = col; t < 5; ++t) {
      M[col][t] = h_gf16_mul(M[col][t], inv);
    }
    for (int row = 0; row < 4; ++row) {
      if (row == col || !M[row][col]) continue;
      uint8_t f = M[row][col];
      for (int t = col; t < 5; ++t) {
        M[row][t] ^= h_gf16_mul(f, M[col][t]);
      }
    }
  }

  for (int t = 0; t < 4; ++t) {
    code[CW_RS_K + t] = M[t][4];
  }
}

__device__ __forceinline__ uint8_t d_gf16_mul(uint8_t a, uint8_t b) {
  if (!a || !b) return 0;
  return d_gf16_exp[d_gf16_log[a] + d_gf16_log[b]];
}

__device__ __forceinline__ uint8_t d_gf16_div(uint8_t a, uint8_t b) {
  if (!a) return 0;
  return d_gf16_exp[(d_gf16_log[a] + 15 - d_gf16_log[b]) % 15];
}

__global__ void cw29_rs_dec_kernel(const uint8_t* __restrict__ in_all,
                                   uint8_t* __restrict__ out_all,
                                   int32_t* __restrict__ status_out, int batch,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int b = tid; b < batch; b += stride) {
    const uint8_t* src = in_all + static_cast<size_t>(b) * CW_RS_N;
    uint8_t* dst = out_all + static_cast<size_t>(b) * CW_RS_N;

    uint8_t code[CW_RS_N];
    for (int j = 0; j < CW_RS_N; ++j) {
      code[j] = src[j];
    }

    uint8_t syn[4];
    int errors = 0;
    for (int i = 0; i < 4; ++i) {
      uint8_t s = 0;
      uint8_t a = d_gf16_exp[i + 1];
      uint8_t x = 1;
      for (int j = 0; j < CW_RS_N; ++j) {
        s ^= d_gf16_mul(code[j], x);
        x = d_gf16_mul(x, a);
      }
      syn[i] = s;
      if (s) errors = 1;
    }

    int32_t rc = -1;
    if (!errors) {
      rc = 0;
    } else if (syn[0] && syn[1]) {
      uint8_t X = d_gf16_div(syn[1], syn[0]);
      uint8_t Y = d_gf16_div(syn[0], X);
      if (syn[2] == d_gf16_mul(syn[1], X) && syn[3] == d_gf16_mul(syn[2], X)) {
        int loc = -1;
        uint8_t p = 1;
        for (int i = 0; i < CW_RS_N; ++i) {
          if (p == X) {
            loc = i;
            break;
          }
          p = d_gf16_mul(p, d_gf16_exp[1]);
        }
        if (loc >= 0) {
          code[loc] ^= Y;
          rc = 1;
        }
      }
    }

    for (int j = 0; j < CW_RS_N; ++j) {
      dst[j] = code[j];
    }
    status_out[b] = rc;
  }
}

static constexpr int CW29_SMEM_THREADS = 512;
static constexpr int CW29_SMEM_BATCH = 512;
static constexpr int CW29_SMEM_REPS = 64;

__device__ __forceinline__ uint8_t cw29_sm_gf16_mul(const uint8_t* s_exp,
                                                    const uint8_t* s_log,
                                                    uint8_t a, uint8_t b) {
  if (!a || !b) return 0;
  return s_exp[s_log[a] + s_log[b]];
}

__device__ __forceinline__ uint8_t cw29_sm_gf16_div(const uint8_t* s_exp,
                                                    const uint8_t* s_log,
                                                    uint8_t a, uint8_t b) {
  if (!a) return 0;
  return s_exp[(s_log[a] + 15 - s_log[b]) % 15];
}

__global__ void cw29_rs_dec_smem_kernel(const uint8_t* __restrict__ in_all,
                                        uint8_t* __restrict__ out_all,
                                        int32_t* __restrict__ status_out,
                                        uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 15*512 (7.5KB) + 15*512 (7.5KB) + 512*4 (2KB) + 48B ~= 17.1KB <= 48KB
  __shared__ uint8_t s_in[CW_RS_N][CW29_SMEM_BATCH];
  __shared__ uint8_t s_out[CW_RS_N][CW29_SMEM_BATCH];
  __shared__ int32_t s_status[CW29_SMEM_BATCH];
  __shared__ uint8_t s_exp[32];
  __shared__ uint8_t s_log[16];

  const int tid = threadIdx.x;
  if (tid < 32) s_exp[tid] = d_gf16_exp[tid];
  if (tid < 16) s_log[tid] = d_gf16_log[tid];
  const uint8_t* g_in = in_all + static_cast<size_t>(tid) * CW_RS_N;
  for (int j = 0; j < CW_RS_N; ++j) {
    s_in[j][tid] = g_in[j];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW29_SMEM_REPS; ++rep) {
    uint8_t scale =
        (rep < CW29_SMEM_REPS - 1) ? static_cast<uint8_t>((rep % 15) + 1) : 1u;
    uint8_t code[CW_RS_N];
#pragma unroll
    for (int j = 0; j < CW_RS_N; ++j) {
      uint8_t v = s_in[j][tid];
      code[j] = (rep < CW29_SMEM_REPS - 1)
                    ? cw29_sm_gf16_mul(s_exp, s_log, v, scale)
                    : v;
    }

    uint8_t syn[4];
    int errors = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint8_t s = 0;
      uint8_t a = s_exp[i + 1];
      uint8_t x = 1;
#pragma unroll
      for (int j = 0; j < CW_RS_N; ++j) {
        s ^= cw29_sm_gf16_mul(s_exp, s_log, code[j], x);
        x = cw29_sm_gf16_mul(s_exp, s_log, x, a);
      }
      syn[i] = s;
      if (s) errors = 1;
    }

    int32_t rc = -1;
    if (!errors) {
      rc = 0;
    } else if (syn[0] && syn[1]) {
      uint8_t X = cw29_sm_gf16_div(s_exp, s_log, syn[1], syn[0]);
      uint8_t Y = cw29_sm_gf16_div(s_exp, s_log, syn[0], X);
      if (syn[2] == cw29_sm_gf16_mul(s_exp, s_log, syn[1], X) &&
          syn[3] == cw29_sm_gf16_mul(s_exp, s_log, syn[2], X)) {
        int loc = -1;
        uint8_t p = 1;
        for (int i = 0; i < CW_RS_N; ++i) {
          if (p == X) {
            loc = i;
            break;
          }
          p = cw29_sm_gf16_mul(s_exp, s_log, p, s_exp[1]);
        }
        if (loc >= 0) {
          code[loc] ^= Y;
          rc = 1;
        }
      }
    }

#pragma unroll
    for (int j = 0; j < CW_RS_N; ++j) {
      s_out[j][tid] = code[j];
    }
    s_status[tid] = rc;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  uint8_t* g_out = out_all + static_cast<size_t>(tid) * CW_RS_N;
  for (int j = 0; j < CW_RS_N; ++j) {
    g_out[j] = s_out[j][tid];
  }
  status_out[tid] = s_status[tid];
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
                 "Unsupported --impl %s for cw29_rs_dec (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW29_SMEM_BATCH;
    uint8_t base_codes[64][CW_RS_N];
    for (int t = 0; t < 64; ++t) {
      uint8_t msg[CW_RS_K];
      if (t == 0) {
        for (int i = 0; i < CW_RS_K; ++i) msg[i] = static_cast<uint8_t>(i + 1);
      } else {
        uint32_t seed = static_cast<uint32_t>(t * 2246822519u + 11u);
        for (int i = 0; i < CW_RS_K; ++i) {
          seed = seed * 1664525u + 1013904223u;
          msg[i] = static_cast<uint8_t>((seed >> 16) & 0x0Fu);
        }
      }
      host_rs_encode(msg, base_codes[t]);
    }

    constexpr size_t code_bytes = static_cast<size_t>(batch) * CW_RS_N;
    constexpr size_t status_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    std::vector<uint8_t> h_in(code_bytes);
    std::vector<uint8_t> h_out(code_bytes, 0);
    std::vector<int32_t> h_status(batch, 0);

    for (int b = 0; b < batch; ++b) {
      uint8_t* dst = h_in.data() + static_cast<size_t>(b) * CW_RS_N;
      std::memcpy(dst, base_codes[b & 63], CW_RS_N);
      int mode = b & 7;
      if (mode == 0) {
        // Clean codeword (expected rc = 0).
      } else if (mode == 7) {
        int p1 = b % CW_RS_N;
        int p2 = (p1 + 1 + (b % (CW_RS_N - 1))) % CW_RS_N;
        uint8_t e1 = static_cast<uint8_t>(1 + (b % 15));
        uint8_t e2 = static_cast<uint8_t>(1 + ((b * 7 + 3) % 15));
        dst[p1] ^= e1;
        dst[p2] ^= e2;
      } else {
        int pos = b % CW_RS_N;
        uint8_t err = static_cast<uint8_t>(1 + ((b * 5 + 2) % 15));
        dst[pos] ^= err;
      }
    }

    uint8_t *d_in = nullptr, *d_out = nullptr;
    int32_t* d_status = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, code_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, code_bytes));
    CUDA_CHECK(cudaMalloc(&d_status, status_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), code_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw29_rs_dec_smem_kernel<<<1, CW29_SMEM_THREADS>>>(d_in, d_out, d_status, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, code_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, status_bytes,
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = code_bytes + static_cast<size_t>(batch);
    if (cli.verify) {
      uint8_t ref_buf[CW_RS_N];
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch) * (CW_RS_N + 1);
      vs.mismatch_count = 0;
      for (int b = 0; b < batch; ++b) {
        std::memcpy(ref_buf, h_in.data() + static_cast<size_t>(b) * CW_RS_N,
                    CW_RS_N);
        int32_t ref_rc = ReedSolomon_decode(ref_buf);
        if (h_status[b] != ref_rc) {
          ++vs.mismatch_count;
          double d = std::fabs(static_cast<double>(h_status[b]) -
                               static_cast<double>(ref_rc));
          if (d > vs.max_abs_err) vs.max_abs_err = d;
        }
        const uint8_t* got = h_out.data() + static_cast<size_t>(b) * CW_RS_N;
        for (int j = 0; j < CW_RS_N; ++j) {
          if (got[j] != ref_buf[j]) {
            ++vs.mismatch_count;
            double d = std::fabs(static_cast<double>(got[j]) -
                                 static_cast<double>(ref_buf[j]));
            if (d > vs.max_abs_err) vs.max_abs_err = d;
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
    CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw29_rs_dec";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint8";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",RS(15,11),reps=" +
                     std::to_string(CW29_SMEM_REPS);
    rec.denom_type = "symbol";
    rec.denom_count = static_cast<uint64_t>(CW29_SMEM_REPS) *
                      static_cast<uint64_t>(code_bytes);
    rec.flops = static_cast<double>(CW29_SMEM_REPS) * static_cast<double>(batch) * 140.0;
    rec.bytes_moved = static_cast<double>(CW29_SMEM_REPS) *
                      (2.0 * static_cast<double>(code_bytes) +
                       static_cast<double>(status_bytes));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW29_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, 17.1KB SMEM, clock64)";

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

  // Build 64 distinct valid base codewords, then tile & inject deterministic errors.
  uint8_t base_codes[64][CW_RS_N];
  for (int t = 0; t < 64; ++t) {
    uint8_t msg[CW_RS_K];
    if (t == 0) {
      for (int i = 0; i < CW_RS_K; ++i) msg[i] = static_cast<uint8_t>(i + 1);
    } else {
      uint32_t seed = static_cast<uint32_t>(t * 2246822519u + 11u);
      for (int i = 0; i < CW_RS_K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        msg[i] = static_cast<uint8_t>((seed >> 16) & 0x0Fu);
      }
    }
    host_rs_encode(msg, base_codes[t]);
  }

  const size_t code_bytes = static_cast<size_t>(batch) * CW_RS_N;
  const size_t status_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  std::vector<uint8_t> h_in(code_bytes);
  std::vector<uint8_t> h_out(code_bytes, 0);
  std::vector<int32_t> h_status(batch, 0);

  for (int b = 0; b < batch; ++b) {
    uint8_t* dst = h_in.data() + static_cast<size_t>(b) * CW_RS_N;
    std::memcpy(dst, base_codes[b & 63], CW_RS_N);
    if (batch == 1) {
      // Single-symbol error on upu tier.
      dst[4] ^= 7;
    } else {
      int mode = b & 7;
      if (mode == 0) {
        // Clean codeword (expected rc = 0).
      } else if (mode == 7) {
        // Double-symbol error (expected rc = -1).
        int p1 = b % CW_RS_N;
        int p2 = (p1 + 1 + (b % (CW_RS_N - 1))) % CW_RS_N;
        uint8_t e1 = static_cast<uint8_t>(1 + (b % 15));
        uint8_t e2 = static_cast<uint8_t>(1 + ((b * 7 + 3) % 15));
        dst[p1] ^= e1;
        dst[p2] ^= e2;
      } else {
        // Single-symbol error (expected rc = 1).
        int pos = b % CW_RS_N;
        uint8_t err = static_cast<uint8_t>(1 + ((b * 5 + 2) % 15));
        dst[pos] ^= err;
      }
    }
  }

  uint8_t *d_in = nullptr, *d_out = nullptr;
  int32_t* d_status = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, code_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, code_bytes));
  CUDA_CHECK(cudaMalloc(&d_status, status_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), code_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw29_rs_dec_kernel<<<blocks, threads>>>(d_in, d_out, d_status, batch,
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, code_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, status_bytes,
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = code_bytes + static_cast<size_t>(batch);
  if (cli.verify) {
    const int check_batch = (batch < 64) ? batch : 64;
    uint8_t ref_buf[CW_RS_N];
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch) * (CW_RS_N + 1);
    vs.mismatch_count = 0;
    for (int b = 0; b < check_batch; ++b) {
      std::memcpy(ref_buf, h_in.data() + static_cast<size_t>(b) * CW_RS_N,
                  CW_RS_N);
      int32_t ref_rc = ReedSolomon_decode(ref_buf);
      if (h_status[b] != ref_rc) {
        ++vs.mismatch_count;
        double d = std::fabs(static_cast<double>(h_status[b]) -
                             static_cast<double>(ref_rc));
        if (d > vs.max_abs_err) vs.max_abs_err = d;
      }
      const uint8_t* got = h_out.data() + static_cast<size_t>(b) * CW_RS_N;
      for (int j = 0; j < CW_RS_N; ++j) {
        if (got[j] != ref_buf[j]) {
          ++vs.mismatch_count;
          double d = std::fabs(static_cast<double>(got[j]) -
                               static_cast<double>(ref_buf[j]));
          if (d > vs.max_abs_err) vs.max_abs_err = d;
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
  CUDA_CHECK(cudaFree(d_status));

  BenchRecord rec;
  rec.case_id = "cw29_rs_dec";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint8";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",RS(15,11)";
  rec.denom_type = "symbol";
  rec.denom_count = static_cast<uint64_t>(code_bytes);
  rec.flops = static_cast<double>(batch) * 140.0;
  rec.bytes_moved = 2.0 * static_cast<double>(code_bytes) +
                    static_cast<double>(status_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-codeword batched GF(16) RS(15,11) decode (out-of-place)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
