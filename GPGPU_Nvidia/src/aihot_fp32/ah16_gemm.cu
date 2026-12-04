// ============================================================================
// File: app/gpu/aihot_fp32/ah16_gemm.cu
// Description:
//     CUDA benchmark for AH16 GEMM: C[M,N] = A[M,K] * B[K,N] (row-major).
//     Links directly against app/aihot_fp32/ah16_gemm/ah16_gemm.c
//     (-DAIHOT_NO_MAIN) as CPU FP32 golden reference.
//
//     Supports 4 implementations (--impl):
//       - cuda_core      : Hand-written 64x64x16 tiled FP32 CUDA Core kernel
//       - cublas_fp32    : cuBLAS strictly pedantic FP32 (TF32 disabled)
//       - cublas_tf32    : cuBLAS FP32 I/O with TF32 Tensor Core (sm >= 80)
//       - cublas_fp16_tc : cuBLAS FP16 inputs + FP32 accumulation on Tensor Core
// ============================================================================

#include "../gpu_bench.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void gemm_fp32(int M, int N, int K, const float* A, const float* B, float* C);
}

#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t st__ = (call);                                              \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
      std::fprintf(stderr, "cuBLAS error at %s:%d (%s): status=%d\n",          \
                   __FILE__, __LINE__, #call, static_cast<int>(st__));         \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

namespace {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int THREADS_PER_BLOCK = (BM / TM) * (BN / TN);  // 256

__global__ void gemm_fp32_tiled_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C, int M, int N,
                                       int K, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  __shared__ float As[BM][BK + 1];
  __shared__ float Bs[BK][BN + 1];

  const int tiles_m = (M + BM - 1) / BM;
  const int tiles_n = (N + BN - 1) / BN;
  const int total_tiles = tiles_m * tiles_n;

  const int tid = threadIdx.x;
  const int tx = tid % (BN / TN);
  const int ty = tid / (BN / TN);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int tile_m = tile_id / tiles_n;
    const int tile_n = tile_id % tiles_n;
    const int row_base = tile_m * BM;
    const int col_base = tile_n * BN;

    float acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
      for (int c = 0; c < TN; ++c) {
        acc[r][c] = 0.0f;
      }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
      for (int idx = tid; idx < BM * BK; idx += THREADS_PER_BLOCK) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = row_base + r;
        int gc = k0 + c;
        As[r][c] =
            (gr < M && gc < K) ? A[static_cast<size_t>(gr) * K + gc] : 0.0f;
      }
#pragma unroll
      for (int idx = tid; idx < BK * BN; idx += THREADS_PER_BLOCK) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = k0 + r;
        int gc = col_base + c;
        Bs[r][c] =
            (gr < K && gc < N) ? B[static_cast<size_t>(gr) * N + gc] : 0.0f;
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        float a_reg[TM];
        float b_reg[TN];
#pragma unroll
        for (int r = 0; r < TM; ++r) {
          a_reg[r] = As[ty * TM + r][kk];
        }
#pragma unroll
        for (int c = 0; c < TN; ++c) {
          b_reg[c] = Bs[kk][tx * TN + c];
        }
#pragma unroll
        for (int r = 0; r < TM; ++r) {
#pragma unroll
          for (int c = 0; c < TN; ++c) {
            acc[r][c] = fmaf(a_reg[r], b_reg[c], acc[r][c]);
          }
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < TM; ++r) {
      int gr = row_base + ty * TM + r;
      if (gr < M) {
#pragma unroll
        for (int c = 0; c < TN; ++c) {
          int gc = col_base + tx * TN + c;
          if (gc < N) {
            C[static_cast<size_t>(gr) * N + gc] = acc[r][c];
          }
        }
      }
    }
  }
}

__global__ void float_to_half_kernel(const float* __restrict__ src,
                                     __half* __restrict__ dst, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = idx; i < n; i += stride) {
    dst[i] = __float2half(src[i]);
  }
}

constexpr int SMEM_DIM = 32;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void gemm_fp32_smem_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* __restrict__ C, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  __shared__ float sA[SMEM_DIM][SMEM_DIM];
  __shared__ float sB[SMEM_DIM][SMEM_DIM];
  __shared__ float sC[SMEM_DIM][SMEM_DIM];

  const int tid = threadIdx.x;
  const int r0 = tid >> 5;            // 0..15
  const int r1 = (tid + 512) >> 5;    // 16..31
  const int c = tid & 31;             // 0..31

  sA[r0][c] = A[r0 * SMEM_DIM + c];
  sA[r1][c] = A[r1 * SMEM_DIM + c];
  sB[r0][c] = B[r0 * SMEM_DIM + c];
  sB[r1][c] = B[r1 * SMEM_DIM + c];
  __syncthreads();

  const volatile float* vsA = &sA[0][0];
  const volatile float* vsB = &sB[0][0];
  volatile float* vsC = &sC[0][0];

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float bias = static_cast<float>(reps - 1 - rep) * 1e-6f;
    float acc0 = bias;
    float acc1 = bias;
#pragma unroll
    for (int k = 0; k < SMEM_DIM; ++k) {
      float b = vsB[k * SMEM_DIM + c];
      acc0 = fmaf(vsA[r0 * SMEM_DIM + k], b, acc0);
      acc1 = fmaf(vsA[r1 * SMEM_DIM + k], b, acc1);
    }
    vsC[r0 * SMEM_DIM + c] = acc0;
    vsC[r1 * SMEM_DIM + c] = acc1;
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  C[r0 * SMEM_DIM + c] = sC[r0][c];
  C[r1 * SMEM_DIM + c] = sC[r1][c];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int m_ov = -1, n_ov = -1, k_ov = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m_ov = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32" &&
      cli.impl != "cublas_tf32" && cli.impl != "cublas_fp16_tc") {
    std::fprintf(stderr,
                 "Unsupported --impl %s (use cuda_core | cublas_fp32 | "
                 "cublas_tf32 | cublas_fp16_tc)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.impl == "cublas_tf32" && !dev.arch.has_tf32) {
    std::fprintf(stderr,
                 "cublas_tf32 requires sm_80+ (detected sm_%d%d)\n", dev.major,
                 dev.minor);
    return 4;
  }

  if (cli.tier == "smem") {
    if (cli.impl != "cuda_core") return 4;
    const int M = SMEM_DIM, N = SMEM_DIM, K = SMEM_DIM, reps = SMEM_REPS;
    const size_t sz = static_cast<size_t>(M) * N;
    std::vector<float> h_A(sz), h_B(sz), h_C(sz, 0.0f);
    for (size_t i = 0; i < sz; ++i) {
      h_A[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
      h_B[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
    }
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sz * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < cli.warmup; ++i) gemm_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_A, d_B, d_C, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> cyc_s;
    cyc_s.reserve(runs);
    for (int i = 0; i < runs; ++i) {
      gemm_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_A, d_B, d_C, reps, d_cyc);
      CUDA_CHECK(cudaDeviceSynchronize());
      uint64_t hc = 0;
      CUDA_CHECK(cudaMemcpy(&hc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_s.push_back(static_cast<double>(hc));
    }
    std::sort(cyc_s.begin(), cyc_s.end());
    double med_cyc = cyc_s[cyc_s.size() / 2];
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, sz * sizeof(float), cudaMemcpyDeviceToHost));
    VerifyStats vs; vs.total_elements = sz;
    if (cli.verify) {
      std::vector<float> h_ref(sz, 0.0f);
      gemm_fp32(M, N, K, h_A.data(), h_B.data(), h_ref.data());
      vs.mode = "full"; vs.checked_elements = sz;
      for (size_t i = 0; i < sz; ++i) {
        double diff = std::fabs(static_cast<double>(h_C[i]) - static_cast<double>(h_ref[i]));
        double rel = (std::fabs(h_ref[i]) > 1e-12) ? (diff / std::fabs(h_ref[i])) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= 1e-4 || rel <= 1e-4)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else vs.passed = true;
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah16_gemm"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "32x32x32,REPS=64(SMEM)"; rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(reps) * M * N;
    rec.flops = 2.0 * static_cast<double>(reps) * M * N * K;
    rec.bytes_moved = 3.0 * static_cast<double>(reps) * sz * sizeof(float);
    rec.grid_dim = "1"; rec.block_dim = "512"; rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 32x32x32 FP32 GEMM (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int M = 16, N = 16, K = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    M = 16;
    N = 16;
    K = 16;
  } else if (cli.tier == "sm1") {
    M = 256;
    N = 256;
    K = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    M = 2048;
    N = 2048;
    K = 2048;
  } else if (cli.tier == "custom") {
    M = 512;
    N = 512;
    K = 512;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_ov > 0) M = m_ov;
  if (n_ov > 0) N = n_ov;
  if (k_ov > 0) K = k_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t size_a = static_cast<size_t>(M) * K;
  const size_t size_b = static_cast<size_t>(K) * N;
  const size_t size_c = static_cast<size_t>(M) * N;

  std::vector<float> h_A(size_a), h_B(size_b), h_C(size_c, 0.0f);
  for (size_t i = 0; i < size_a; ++i) {
    h_A[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (size_t i = 0; i < size_b; ++i) {
    h_B[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
  }

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_a * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, size_b * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, size_c * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_a * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_b * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  TimingStats timing{};
  int active_sms = -1;
  std::string grid_str = "lib_managed";
  std::string block_str = "lib_managed";
  std::string precision = "fp32";
  bool uses_tc = false;
  std::string notes;
  double bytes_moved =
      static_cast<double>(size_a + size_b + size_c) * sizeof(float);

  if (cli.impl == "cuda_core") {
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    int blocks = tiles_m * tiles_n;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
    grid_str = std::to_string(blocks);
    block_str = std::to_string(THREADS_PER_BLOCK);

    auto launch = [&](uint32_t* sm_hits) {
      gemm_fp32_tiled_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_A, d_B, d_C, M, N,
                                                            K, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    };

    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();

    timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
    notes = "64x64x16 shared-mem 4x4 reg-tiled; pure FP32 CUDA Core";
  } else {
    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
      precision = "fp32";
      uses_tc = false;
      notes = "cuBLAS CUBLAS_COMPUTE_32F_PEDANTIC (TF32 disabled, CUDA Core ceiling)";
      timing = measure_kernel_us(
          [&]() {
            // Row-major C(M,N)=A(M,K)*B(K,N) <=> Col-major C^T(N,M)=B^T(N,K)*A^T(K,M)
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B,
                CUDA_R_32F, N, d_A, CUDA_R_32F, K, &beta, d_C, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
          },
          cli.warmup, cli.iters);
    } else if (cli.impl == "cublas_tf32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
      precision = "tf32_tc";
      uses_tc = true;
      notes = "cuBLAS CUBLAS_COMPUTE_32F_FAST_TF32 (Tensor Core, 10-bit mantissa)";
      timing = measure_kernel_us(
          [&]() {
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B,
                CUDA_R_32F, N, d_A, CUDA_R_32F, K, &beta, d_C, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          },
          cli.warmup, cli.iters);
    } else if (cli.impl == "cublas_fp16_tc") {
      __half *d_A16 = nullptr, *d_B16 = nullptr;
      CUDA_CHECK(cudaMalloc(&d_A16, size_a * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_B16, size_b * sizeof(__half)));
      int cvt_blocks = dev.total_sms * 8;
      float_to_half_kernel<<<cvt_blocks, 256>>>(d_A, d_A16, size_a);
      float_to_half_kernel<<<cvt_blocks, 256>>>(d_B, d_B16, size_b);
      CUDA_CHECK(cudaDeviceSynchronize());

      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      precision = "fp16_in_fp32_acc_tc";
      uses_tc = true;
      bytes_moved = static_cast<double>(size_a + size_b) * sizeof(__half) +
                    static_cast<double>(size_c) * sizeof(float);
      notes = "cuBLAS FP16 inputs + FP32 output/acc on Tensor Core (cast outside timing)";
      timing = measure_kernel_us(
          [&]() {
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B16,
                CUDA_R_16F, N, d_A16, CUDA_R_16F, K, &beta, d_C, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          },
          cli.warmup, cli.iters);

      CUDA_CHECK(cudaFree(d_A16));
      CUDA_CHECK(cudaFree(d_B16));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    if (grid_cap > 0) {
      notes += "; grid_cap ignored by cuBLAS";
    }
  }

  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size_c * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = size_c;
  if (cli.verify) {
    double tol_abs = 1e-4;
    double tol_rel = 1e-4;
    if (cli.impl == "cublas_tf32") {
      tol_abs = 5e-2;
      tol_rel = 5e-3;
    } else if (cli.impl == "cublas_fp16_tc") {
      tol_abs = 1e-1;
      tol_rel = 1e-2;
    }

    auto check_elem = [&](float got, float ref) {
      double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
      double denom = std::fabs(static_cast<double>(ref));
      double rel = (denom > 1e-12) ? (diff / denom) : diff;
      if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      if (rel > vs.max_rel_err) vs.max_rel_err = rel;
      if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
    };

    const uint64_t work = static_cast<uint64_t>(M) * N * K;
    if (work <= (1ULL << 24)) {
      std::vector<float> h_ref(size_c, 0.0f);
      gemm_fp32(M, N, K, h_A.data(), h_B.data(), h_ref.data());
      vs.mode = "full";
      vs.checked_elements = size_c;
      for (size_t idx = 0; idx < size_c; ++idx) {
        check_elem(h_C[idx], h_ref[idx]);
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      std::vector<int> rows;
      const int sample_rows = (M < 32) ? M : 32;
      for (int s = 0; s < sample_rows; ++s) {
        int r = (sample_rows == 1) ? 0 : (s * (M - 1)) / (sample_rows - 1);
        if (rows.empty() || rows.back() != r) rows.push_back(r);
      }
      std::vector<float> ref_row(N, 0.0f);
      vs.mode = "sampled_rows";
      vs.checked_elements = rows.size() * static_cast<size_t>(N);
      for (int r : rows) {
        gemm_fp32(1, N, K, h_A.data() + static_cast<size_t>(r) * K, h_B.data(),
                  ref_row.data());
        const float* got_row = h_C.data() + static_cast<size_t>(r) * N;
        for (int j = 0; j < N; ++j) {
          check_elem(got_row[j], ref_row[j]);
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    }
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  BenchRecord rec;
  rec.case_id = "ah16_gemm";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = precision;
  rec.uses_tensor_core_expected = uses_tc;
  rec.shape_desc = "M=" + std::to_string(M) + ",N=" + std::to_string(N) +
                   ",K=" + std::to_string(K);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(M) * N;
  rec.flops = 2.0 * static_cast<double>(M) * N * K;
  rec.bytes_moved = bytes_moved;
  rec.grid_dim = grid_str;
  rec.block_dim = block_str;
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = notes;

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
