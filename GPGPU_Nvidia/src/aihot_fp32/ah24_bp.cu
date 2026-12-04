// ============================================================================
// File: app/gpu/aihot_fp32/ah24_bp.cu
// Description:
//     CUDA benchmark for AH24 Linear Backprop (FP32 / FP16 TC):
//       dX[M, K] = dY[M, N] @ W^T[N, K]
//       dW[K, N] = X^T[K, M] @ dY[M, N]
//     Tracks:
//       - cuda_core      : tiled shared-memory FP32 GEMM_NT + GEMM_TN (TC=0)
//       - cublas_fp32    : cuBLAS SGEMM CUBLAS_PEDANTIC_MATH (TC=0)
//       - cublas_fp16_tc : cuBLAS GemmEx FP16->FP32 (Tensor Core)
//     Links directly against app/aihot_fp32/ah24_bp/ah24_bp.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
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
void bp_fp32(const float* X, const float* W, const float* dY, float* dX,
             float* dW, int M, int K, int N);
}

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t _st = (call);                                             \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                      \
      std::fprintf(stderr, "cuBLAS error at %s:%d code=%d\n", __FILE__,      \
                   __LINE__, static_cast<int>(_st));                         \
      std::exit(2);                                                          \
    }                                                                        \
  } while (0)

namespace {

constexpr int TILE = 16;

// C[M, N] = A[M, K] @ B^T[K, N], where B is [N, K] row-major
__global__ void gemm_nt_tiled_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  const int tiles_x = (N + TILE - 1) / TILE;
  const int tiles_y = (M + TILE - 1) / TILE;
  const int total_tiles = tiles_x * tiles_y;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const int bx = t % tiles_x;
    const int by = t / tiles_x;
    const int row = by * TILE + threadIdx.y;
    const int col = bx * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int kt = 0; kt < K; kt += TILE) {
      int ak = kt + threadIdx.x;
      As[threadIdx.y][threadIdx.x] =
          (row < M && ak < K) ? A[static_cast<size_t>(row) * K + ak] : 0.0f;
      int bk = kt + threadIdx.y;
      Bs[threadIdx.y][threadIdx.x] =
          (col < N && bk < K) ? B[static_cast<size_t>(col) * K + bk] : 0.0f;
      __syncthreads();
#pragma unroll
      for (int i = 0; i < TILE; ++i) {
        acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
      }
      __syncthreads();
    }
    if (row < M && col < N) {
      C[static_cast<size_t>(row) * N + col] = acc;
    }
  }
}

// C[M, N] = A^T[M, K] @ B[K, N], where A is [K, M] row-major, B is [K, N]
__global__ void gemm_tn_tiled_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  const int tiles_x = (N + TILE - 1) / TILE;
  const int tiles_y = (M + TILE - 1) / TILE;
  const int total_tiles = tiles_x * tiles_y;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const int bx = t % tiles_x;
    const int by = t / tiles_x;
    const int row = by * TILE + threadIdx.y;
    const int col = bx * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int kt = 0; kt < K; kt += TILE) {
      int ak = kt + threadIdx.x;
      As[threadIdx.y][threadIdx.x] =
          (row < M && ak < K) ? A[static_cast<size_t>(ak) * M + row] : 0.0f;
      int bk = kt + threadIdx.y;
      Bs[threadIdx.y][threadIdx.x] =
          (col < N && bk < K) ? B[static_cast<size_t>(bk) * N + col] : 0.0f;
      __syncthreads();
#pragma unroll
      for (int i = 0; i < TILE; ++i) {
        acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
      }
      __syncthreads();
    }
    if (row < M && col < N) {
      C[static_cast<size_t>(row) * N + col] = acc;
    }
  }
}

__global__ void offline_weight_to_half(const float* __restrict__ src,
                                       __half* __restrict__ dst, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (; idx < n; idx += stride) {
    dst[idx] = __float2half(src[idx]);
  }
}

constexpr int SMEM_DIM = 32;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void bp_smem_fp32_kernel(const float* __restrict__ X,
                                    const float* __restrict__ W,
                                    const float* __restrict__ dY,
                                    float* __restrict__ dX,
                                    float* __restrict__ dW,
                                    uint64_t* __restrict__ d_cyc) {
  constexpr int MAT_ELEMS = SMEM_DIM * SMEM_DIM;  // 1024 (4 KB each, 20 KB total)
  __shared__ float s_X[MAT_ELEMS];
  __shared__ float s_W[MAT_ELEMS];
  __shared__ float s_dY[MAT_ELEMS];
  __shared__ float s_dX[MAT_ELEMS];
  __shared__ float s_dW[MAT_ELEMS];

  const int tid = threadIdx.x;
  for (int i = tid; i < MAT_ELEMS; i += SMEM_THREADS) {
    const int r = i >> 5;
    const int col = i & 31;
    s_X[i] = X[i];
    // Transpose W into s_W[col * 32 + r] so warp reads s_W[i * 32 + c] with 0 bank conflicts
    s_W[col * SMEM_DIM + r] = W[i];
    s_dY[i] = dY[i];
  }
  __syncthreads();

  const volatile float* vs_X = s_X;
  const volatile float* vs_W_T = s_W;
  const volatile float* vs_dY = s_dY;
  volatile float* vs_dX = s_dX;
  volatile float* vs_dW = s_dW;

  const int r0 = tid >> 5;           // 0..15
  const int r1 = (tid + 512) >> 5;   // 16..31
  const int c = tid & 31;            // 0..31

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < SMEM_REPS; ++rep) {
    float dx0 = 0.0f, dx1 = 0.0f;
    float dw0 = 0.0f, dw1 = 0.0f;
#pragma unroll
    for (int i = 0; i < SMEM_DIM; ++i) {
      float w_ci = vs_W_T[i * SMEM_DIM + c];
      dx0 += vs_dY[r0 * SMEM_DIM + i] * w_ci;
      dx1 += vs_dY[r1 * SMEM_DIM + i] * w_ci;

      float dy_ic = vs_dY[i * SMEM_DIM + c];
      dw0 += vs_X[i * SMEM_DIM + r0] * dy_ic;
      dw1 += vs_X[i * SMEM_DIM + r1] * dy_ic;
    }
    vs_dX[r0 * SMEM_DIM + c] = dx0;
    vs_dX[r1 * SMEM_DIM + c] = dx1;
    vs_dW[r0 * SMEM_DIM + c] = dw0;
    vs_dW[r1 * SMEM_DIM + c] = dw1;
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < MAT_ELEMS; i += SMEM_THREADS) {
    dX[i] = s_dX[i];
    dW[i] = s_dW[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int m_ov = -1, k_ov = -1, n_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m_ov = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_ov = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32" &&
      cli.impl != "cublas_fp16_tc") {
    std::fprintf(stderr, "Unsupported --impl %s for ah24_bp\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int M = SMEM_DIM;
    constexpr int K = SMEM_DIM;
    constexpr int N = SMEM_DIM;
    constexpr size_t x_elems = static_cast<size_t>(M) * K;
    constexpr size_t w_elems = static_cast<size_t>(K) * N;
    constexpr size_t dy_elems = static_cast<size_t>(M) * N;
    constexpr uint64_t macs_per_rep = 2ULL * M * K * N;

    std::vector<float> h_X(x_elems), h_W(w_elems), h_dY(dy_elems);
    std::vector<float> h_dX(x_elems, 0.0f), h_dW(w_elems, 0.0f);
    for (size_t i = 0; i < x_elems; ++i) {
      h_X[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }
    for (size_t i = 0; i < w_elems; ++i) {
      h_W[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
    }
    for (size_t i = 0; i < dy_elems; ++i) {
      h_dY[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f;
    }

    float *d_X = nullptr, *d_W = nullptr, *d_dY = nullptr, *d_dX = nullptr,
          *d_dW = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, x_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dY, dy_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dX, x_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dW, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_dY, h_dY.data(), dy_elems * sizeof(float), cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      bp_smem_fp32_kernel<<<1, SMEM_THREADS>>>(d_X, d_W, d_dY, d_dX, d_dW, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < cli.warmup; ++i) launch_smem();
    CUDA_CHECK(cudaDeviceSynchronize());

    const int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_samples, cyc_samples;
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
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_dX.data(), d_dX, x_elems * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_dW.data(), d_dW, w_elems * sizeof(float), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = x_elems + w_elems;
    if (cli.verify) {
      const double tol_abs = 1e-3;
      const double tol_rel = 1e-4;
      std::vector<float> ref_dX(x_elems, 0.0f), ref_dW(w_elems, 0.0f);
      bp_fp32(h_X.data(), h_W.data(), h_dY.data(), ref_dX.data(), ref_dW.data(),
              M, K, N);
      vs.mode = "full";
      vs.checked_elements = x_elems + w_elems;
      for (size_t i = 0; i < x_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_dX[i]) - static_cast<double>(ref_dX[i]));
        double denom = std::fabs(static_cast<double>(ref_dX[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      for (size_t i = 0; i < w_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_dW[i]) - static_cast<double>(ref_dW[i]));
        double denom = std::fabs(static_cast<double>(ref_dW[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_dY));
    CUDA_CHECK(cudaFree(d_dX));
    CUDA_CHECK(cudaFree(d_dW));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t total_macs = static_cast<uint64_t>(SMEM_REPS) * macs_per_rep;
    BenchRecord rec;
    rec.case_id = "ah24_bp";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "M=32,K=32,N=32,reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "product";
    rec.denom_count = total_macs;
    rec.flops = 2.0 * static_cast<double>(total_macs);
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      (2.0 * static_cast<double>(x_elems) +
                       2.0 * static_cast<double>(w_elems) +
                       static_cast<double>(dy_elems)) *
                      sizeof(float);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: 32x32x32 FP32 GEMM_NT + GEMM_TN resident in 20KB SMEM/LDS, 64 reps, clock64()";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int M = 8, K = 16, N = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    M = 8;
    K = 16;
    N = 8;
  } else if (cli.tier == "sm1") {
    M = 256;
    K = 256;
    N = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    M = 2048;
    K = 2048;
    N = 2048;
  } else if (cli.tier == "custom") {
    M = 512;
    K = 512;
    N = 512;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_ov > 0) M = m_ov;
  if (k_ov > 0) K = k_ov;
  if (n_ov > 0) N = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t x_elems = static_cast<size_t>(M) * K;
  const size_t w_elems = static_cast<size_t>(K) * N;
  const size_t dy_elems = static_cast<size_t>(M) * N;
  const uint64_t total_macs = 2ULL * static_cast<uint64_t>(M) * K * N;

  std::vector<float> h_X(x_elems), h_W(w_elems), h_dY(dy_elems);
  std::vector<float> h_dX(x_elems, 0.0f), h_dW(w_elems, 0.0f);
  for (size_t i = 0; i < x_elems; ++i) {
    h_X[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (size_t i = 0; i < w_elems; ++i) {
    h_W[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
  }
  for (size_t i = 0; i < dy_elems; ++i) {
    h_dY[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f;
  }

  float *d_X = nullptr, *d_W = nullptr, *d_dY = nullptr, *d_dX = nullptr,
        *d_dW = nullptr;
  CUDA_CHECK(cudaMalloc(&d_X, x_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_W, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dY, dy_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dX, x_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dW, w_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dY, h_dY.data(), dy_elems * sizeof(float), cudaMemcpyHostToDevice));
  });

  int active_sms = -1;
  std::string grid_str = "lib";
  std::string block_str = "lib";
  TimingStats timing;
  std::string notes;
  std::string precision = "fp32";
  bool uses_tc = false;

  if (cli.impl == "cuda_core") {
    const int tx1 = (K + TILE - 1) / TILE, ty1 = (M + TILE - 1) / TILE;
    const int tx2 = (N + TILE - 1) / TILE, ty2 = (K + TILE - 1) / TILE;
    int b1 = tx1 * ty1;
    int b2 = tx2 * ty2;
    if (b1 > dev.total_sms * 32) b1 = dev.total_sms * 32;
    if (b2 > dev.total_sms * 32) b2 = dev.total_sms * 32;
    if (grid_cap > 0 && b1 > grid_cap) b1 = grid_cap;
    if (grid_cap > 0 && b2 > grid_cap) b2 = grid_cap;
    if (b1 < 1) b1 = 1;
    if (b2 < 1) b2 = 1;
    dim3 bdim(TILE, TILE);
    grid_str = std::to_string(b1) + "+" + std::to_string(b2);
    block_str = "16x16";

    auto launch = [&](uint32_t* sm_hits) {
      gemm_nt_tiled_kernel<<<b1, bdim>>>(d_dY, d_W, d_dX, M, K, N, sm_hits);
      gemm_tn_tiled_kernel<<<b2, bdim>>>(d_X, d_dY, d_dW, K, N, M, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    };
    if (!cli.ncu_mode) {
      SmProbeBuffer sm_probe;
      sm_probe.init(dev.total_sms);
      launch(sm_probe.d_hits);
      CUDA_CHECK(cudaDeviceSynchronize());
      active_sms = sm_probe.count_active_sms(dev.total_sms);
      sm_probe.destroy();
    }
    if (cli.ncu_mode) {
      launch(nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
    }
    notes = "16x16 shared-mem tiled FP32 GEMM_NT + GEMM_TN (CUDA Core)";
  } else if (cli.impl == "cublas_fp32") {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    const float alpha = 1.0f, beta = 0.0f;
    // dX[M,K] = dY[M,N] * W^T[N,K] => col-major dX^T[K,M] = W[K,N] * dY^T[N,M]
    //   wait: W row-major [K,N] is W^T col-major [N,K], so op_T(W^T) = W[K,N]!
    // dW[K,N] = X^T[K,M] * dY[M,N] => col-major dW^T[N,K] = dY^T[N,M] * X[M,K]
    //   where X row-major [M,K] is X^T col-major [K,M], so op_T(X^T) = X[M,K]!
    auto launch = [&]() {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, K, M, N,
                               &alpha, d_W, N, d_dY, N, &beta, d_dX, K));
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M,
                               &alpha, d_dY, N, d_X, K, &beta, d_dW, N));
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    notes = "2x cuBLAS SGEMM (dX + dW) with CUBLAS_PEDANTIC_MATH (TC disabled)";
  } else {
    precision = "fp16_in_fp32_acc";
    uses_tc = true;
    __half *d_Xh = nullptr, *d_Wh = nullptr, *d_dYh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xh, x_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Wh, w_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dYh, dy_elems * sizeof(__half)));
    {
      int b = dev.total_sms * 8;
      offline_weight_to_half<<<b, 256>>>(d_X, d_Xh, x_elems);
      offline_weight_to_half<<<b, 256>>>(d_W, d_Wh, w_elems);
      offline_weight_to_half<<<b, 256>>>(d_dY, d_dYh, dy_elems);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, K, M, N,
                                &alpha, d_Wh, CUDA_R_16F, N, d_dYh, CUDA_R_16F,
                                N, &beta, d_dX, CUDA_R_32F, K,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M,
                                &alpha, d_dYh, CUDA_R_16F, N, d_Xh, CUDA_R_16F,
                                K, &beta, d_dW, CUDA_R_32F, N,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_Xh));
    CUDA_CHECK(cudaFree(d_Wh));
    CUDA_CHECK(cudaFree(d_dYh));
    notes = "2x cuBLAS GemmEx FP16->FP32 (dX + dW, Tensor Core)";
  }

  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_dX.data(), d_dX, x_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dW.data(), d_dW, w_elems * sizeof(float), cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = x_elems + w_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 5e-2 : 1e-3;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 1e-4;
    if (total_macs <= 64000000ULL) {
      std::vector<float> ref_dX(x_elems, 0.0f), ref_dW(w_elems, 0.0f);
      bp_fp32(h_X.data(), h_W.data(), h_dY.data(), ref_dX.data(), ref_dW.data(),
              M, K, N);
      vs.mode = "full";
      vs.checked_elements = x_elems + w_elems;
      for (size_t i = 0; i < x_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_dX[i]) - static_cast<double>(ref_dX[i]));
        double denom = std::fabs(static_cast<double>(ref_dX[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      for (size_t i = 0; i < w_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_dW[i]) - static_cast<double>(ref_dW[i]));
        double denom = std::fabs(static_cast<double>(ref_dW[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      // Sampled exact dot checks for large 2048^3 full tier
      vs.mode = "sampled_64x2";
      vs.checked_elements = 128;
      for (int s = 0; s < 64; ++s) {
        int r = (s * 31) % M;
        int c = (s * 37) % K;
        float ref = 0.0f;
        for (int n = 0; n < N; ++n) {
          ref += h_dY[static_cast<size_t>(r) * N + n] *
                 h_W[static_cast<size_t>(c) * N + n];
        }
        float got = h_dX[static_cast<size_t>(r) * K + c];
        double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
        double denom = std::fabs(static_cast<double>(ref));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      for (int s = 0; s < 64; ++s) {
        int r = (s * 41) % K;
        int c = (s * 43) % N;
        float ref = 0.0f;
        for (int m = 0; m < M; ++m) {
          ref += h_X[static_cast<size_t>(m) * K + r] *
                 h_dY[static_cast<size_t>(m) * N + c];
        }
        float got = h_dW[static_cast<size_t>(r) * N + c];
        double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
        double denom = std::fabs(static_cast<double>(ref));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    }
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_dY));
  CUDA_CHECK(cudaFree(d_dX));
  CUDA_CHECK(cudaFree(d_dW));

  BenchRecord rec;
  rec.case_id = "ah24_bp";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = precision;
  rec.uses_tensor_core_expected = uses_tc;
  rec.shape_desc = "M=" + std::to_string(M) + ",K=" + std::to_string(K) +
                   ",N=" + std::to_string(N);
  rec.denom_type = "product";
  rec.denom_count = total_macs;
  rec.flops = 2.0 * static_cast<double>(total_macs);
  rec.bytes_moved = (2.0 * static_cast<double>(x_elems) +
                     2.0 * static_cast<double>(w_elems) +
                     static_cast<double>(dy_elems)) *
                    sizeof(float);
  rec.grid_dim = grid_str;
  rec.block_dim = block_str;
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = notes;

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
