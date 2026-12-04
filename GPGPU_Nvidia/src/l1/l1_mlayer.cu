// ============================================================================
// File: app/gpu/l1/l1_mlayer.cu
// Description:
//     CUDA benchmark for L1 Mlayer: C[m,n] = sum_k A[m,k] * B[k,n] (uint32 wrap)
//     Links directly against app/l1/5_mlayer/l1_mlayer.c (-DL1_REFERENCE_ONLY)
//     for exact bit-for-bit reference verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
size_t l1_mlayer(const uint32_t* A, const uint32_t* B, uint32_t* C, size_t m,
                 size_t k, size_t n);
}

namespace {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int THREADS_PER_BLOCK = (BM / TM) * (BN / TN);  // 256

__global__ void l1_mlayer_tiled_kernel(const uint32_t* __restrict__ A,
                                       const uint32_t* __restrict__ B,
                                       uint32_t* __restrict__ C, int M, int K,
                                       int N, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  // Fast 128-bit vectorized path when M, K, N are multiples of 64/16/64 (e.g. full 1024^3).
  if ((M & 63) == 0 && (K & 15) == 0 && (N & 63) == 0) {
    alignas(16) __shared__ uint32_t AsT[BK][BM];
    alignas(16) __shared__ uint32_t Bs[BK][BN];

    const int tiles_m = M / BM;
    const int tiles_n = N / BN;
    const int total_tiles = tiles_m * tiles_n;

    const int tid = threadIdx.x;
    const int tx = tid & 15;   // 0..15 -> cols tx*4..tx*4+3
    const int ty = tid >> 4;   // 0..15 -> rows ty*4..ty*4+3

    // Load mapping for A (64x16 = 256 uint4) and B (16x64 = 256 uint4): 1 LDG.128 per thread!
    const int a_r = tid >> 2;        // 0..63
    const int a_c4 = tid & 3;        // 0..3 (x4 -> 0,4,8,12)
    const int b_r = tid >> 4;        // 0..15
    const int b_c4 = tid & 15;       // 0..15 (x4 -> 0..60)
    const int K4 = K >> 2;
    const int N4 = N >> 2;
    const uint4* __restrict__ A4 = reinterpret_cast<const uint4*>(A);
    const uint4* __restrict__ B4 = reinterpret_cast<const uint4*>(B);
    uint4* __restrict__ C4 = reinterpret_cast<uint4*>(C);

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
      const int tile_m = tile_id / tiles_n;
      const int tile_n = tile_id % tiles_n;
      const int row_base = tile_m * BM;
      const int col_base4 = (tile_n * BN) >> 2;

      uint32_t acc00 = 0u, acc01 = 0u, acc02 = 0u, acc03 = 0u;
      uint32_t acc10 = 0u, acc11 = 0u, acc12 = 0u, acc13 = 0u;
      uint32_t acc20 = 0u, acc21 = 0u, acc22 = 0u, acc23 = 0u;
      uint32_t acc30 = 0u, acc31 = 0u, acc32 = 0u, acc33 = 0u;

      for (int k0 = 0; k0 < K; k0 += BK) {
        uint4 av = A4[static_cast<size_t>(row_base + a_r) * K4 + (k0 >> 2) + a_c4];
        AsT[a_c4 * 4 + 0][a_r] = av.x;
        AsT[a_c4 * 4 + 1][a_r] = av.y;
        AsT[a_c4 * 4 + 2][a_r] = av.z;
        AsT[a_c4 * 4 + 3][a_r] = av.w;

        reinterpret_cast<uint4*>(Bs[b_r])[b_c4] =
            B4[static_cast<size_t>(k0 + b_r) * N4 + col_base4 + b_c4];
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
          uint4 a4 = reinterpret_cast<const uint4*>(AsT[kk])[ty];
          uint4 b4 = reinterpret_cast<const uint4*>(Bs[kk])[tx];
          acc00 += a4.x * b4.x; acc01 += a4.x * b4.y; acc02 += a4.x * b4.z; acc03 += a4.x * b4.w;
          acc10 += a4.y * b4.x; acc11 += a4.y * b4.y; acc12 += a4.y * b4.z; acc13 += a4.y * b4.w;
          acc20 += a4.z * b4.x; acc21 += a4.z * b4.y; acc22 += a4.z * b4.z; acc23 += a4.z * b4.w;
          acc30 += a4.w * b4.x; acc31 += a4.w * b4.y; acc32 += a4.w * b4.z; acc33 += a4.w * b4.w;
        }
        __syncthreads();
      }

      const size_t c_row = static_cast<size_t>(row_base + ty * 4);
      const size_t c_col4 = static_cast<size_t>(col_base4 + tx);
      C4[(c_row + 0) * N4 + c_col4] = make_uint4(acc00, acc01, acc02, acc03);
      C4[(c_row + 1) * N4 + c_col4] = make_uint4(acc10, acc11, acc12, acc13);
      C4[(c_row + 2) * N4 + c_col4] = make_uint4(acc20, acc21, acc22, acc23);
      C4[(c_row + 3) * N4 + c_col4] = make_uint4(acc30, acc31, acc32, acc33);
    }
    return;
  }

  __shared__ uint32_t As[BM][BK + 1];  // +1 padding reduces bank conflicts
  __shared__ uint32_t Bs[BK][BN + 1];

  const int tiles_m = (M + BM - 1) / BM;
  const int tiles_n = (N + BN - 1) / BN;
  const int total_tiles = tiles_m * tiles_n;

  const int tid = threadIdx.x;
  const int tx = tid % (BN / TN);  // 0..15
  const int ty = tid / (BN / TN);  // 0..15

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    const int tile_m = tile_id / tiles_n;
    const int tile_n = tile_id % tiles_n;
    const int row_base = tile_m * BM;
    const int col_base = tile_n * BN;

    uint32_t acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
      for (int c = 0; c < TN; ++c) {
        acc[r][c] = 0u;
      }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
      for (int idx = tid; idx < BM * BK; idx += THREADS_PER_BLOCK) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = row_base + r;
        int gc = k0 + c;
        As[r][c] = (gr < M && gc < K)
                       ? A[static_cast<size_t>(gr) * K + gc]
                       : 0u;
      }
#pragma unroll
      for (int idx = tid; idx < BK * BN; idx += THREADS_PER_BLOCK) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = k0 + r;
        int gc = col_base + c;
        Bs[r][c] = (gr < K && gc < N)
                       ? B[static_cast<size_t>(gr) * N + gc]
                       : 0u;
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        uint32_t a_reg[TM];
        uint32_t b_reg[TN];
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
            acc[r][c] += a_reg[r] * b_reg[c];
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

constexpr int SMEM_DIM = 32;
constexpr int SMEM_THREADS = 128;
constexpr int SMEM_REPS = 64;

template <int THREADS>
__global__ void l1_mlayer_smem_kernel(const uint32_t* __restrict__ A,
                                      const uint32_t* __restrict__ B,
                                      uint32_t* __restrict__ C,
                                      uint64_t* __restrict__ d_cyc) {
  static_assert((SMEM_DIM * SMEM_DIM) % THREADS == 0 && THREADS >= 64,
                "THREADS must divide 1024 and be >= 64");

  if constexpr (THREADS == 64) {
    // 64 threads = 8x8 blocks of 4x4: ZERO __syncthreads() in loop, ZERO Split-K!
    alignas(16) __shared__ uint32_t sAT[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sB[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sC[SMEM_DIM][SMEM_DIM];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 64) {
      int r = idx >> 5;
      int c = idx & 31;
      sAT[c][r] = A[idx];
      sB[r][c] = B[idx];
    }
    __syncthreads();

    const int ty = tid >> 3;
    const int tx = tid & 7;

    long long t0 = 0;
    if (tid == 0) t0 = clock64();
    __syncthreads();

#pragma unroll 1
    for (int rep = 0; rep < SMEM_REPS; ++rep) {
      uint32_t acc00 = 0u, acc01 = 0u, acc02 = 0u, acc03 = 0u;
      uint32_t acc10 = 0u, acc11 = 0u, acc12 = 0u, acc13 = 0u;
      uint32_t acc20 = 0u, acc21 = 0u, acc22 = 0u, acc23 = 0u;
      uint32_t acc30 = 0u, acc31 = 0u, acc32 = 0u, acc33 = 0u;

#pragma unroll
      for (int k = 0; k < SMEM_DIM; ++k) {
        uint4 a4 = reinterpret_cast<const uint4*>(sAT[k])[ty];
        uint4 b4 = reinterpret_cast<const uint4*>(sB[k])[tx];
        acc00 += a4.x * b4.x; acc01 += a4.x * b4.y; acc02 += a4.x * b4.z; acc03 += a4.x * b4.w;
        acc10 += a4.y * b4.x; acc11 += a4.y * b4.y; acc12 += a4.y * b4.z; acc13 += a4.y * b4.w;
        acc20 += a4.z * b4.x; acc21 += a4.z * b4.y; acc22 += a4.z * b4.z; acc23 += a4.z * b4.w;
        acc30 += a4.w * b4.x; acc31 += a4.w * b4.y; acc32 += a4.w * b4.z; acc33 += a4.w * b4.w;
      }
      reinterpret_cast<uint4*>(sC[ty * 4 + 0])[tx] = make_uint4(acc00, acc01, acc02, acc03);
      reinterpret_cast<uint4*>(sC[ty * 4 + 1])[tx] = make_uint4(acc10, acc11, acc12, acc13);
      reinterpret_cast<uint4*>(sC[ty * 4 + 2])[tx] = make_uint4(acc20, acc21, acc22, acc23);
      reinterpret_cast<uint4*>(sC[ty * 4 + 3])[tx] = make_uint4(acc30, acc31, acc32, acc33);
      asm volatile("" ::: "memory");
    }

    __syncthreads();
    if (tid == 0) {
      long long t1 = clock64();
      d_cyc[0] = static_cast<uint64_t>(t1 - t0);
    }

    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 64) {
      C[idx] = sC[idx >> 5][idx & 31];
    }
  } else if constexpr (THREADS == 128) {
    // 128 threads = 8x16 blocks of 4x2: ZERO __syncthreads(), ZERO Split-K,
    // 4 warps (1 per SM partition), 8 IMADs per (LDS.128 + LDS.64).
    alignas(16) __shared__ uint32_t sAT[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sB[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sC[SMEM_DIM][SMEM_DIM];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      sAT[c][r] = A[idx];
      sB[r][c] = B[idx];
    }
    __syncthreads();

    const int ty = tid >> 4;  // 0..7 -> rows ty*4..ty*4+3
    const int tx = tid & 15;  // 0..15 -> cols tx*2..tx*2+1

    long long t0 = 0;
    if (tid == 0) t0 = clock64();
    __syncthreads();

#pragma unroll 1
    for (int rep = 0; rep < SMEM_REPS; ++rep) {
      uint32_t acc00 = 0u, acc01 = 0u;
      uint32_t acc10 = 0u, acc11 = 0u;
      uint32_t acc20 = 0u, acc21 = 0u;
      uint32_t acc30 = 0u, acc31 = 0u;

      // Software-pipelined prefetch: overlap next-k LDS.128/LDS.64 with current 8 IMADs.
      uint4 a4 = reinterpret_cast<const uint4*>(sAT[0])[ty];
      uint2 b2 = reinterpret_cast<const uint2*>(sB[0])[tx];
#pragma unroll
      for (int k = 0; k < SMEM_DIM - 1; ++k) {
        uint4 a4_next = reinterpret_cast<const uint4*>(sAT[k + 1])[ty];
        uint2 b2_next = reinterpret_cast<const uint2*>(sB[k + 1])[tx];
        acc00 += a4.x * b2.x; acc01 += a4.x * b2.y;
        acc10 += a4.y * b2.x; acc11 += a4.y * b2.y;
        acc20 += a4.z * b2.x; acc21 += a4.z * b2.y;
        acc30 += a4.w * b2.x; acc31 += a4.w * b2.y;
        a4 = a4_next;
        b2 = b2_next;
      }
      acc00 += a4.x * b2.x; acc01 += a4.x * b2.y;
      acc10 += a4.y * b2.x; acc11 += a4.y * b2.y;
      acc20 += a4.z * b2.x; acc21 += a4.z * b2.y;
      acc30 += a4.w * b2.x; acc31 += a4.w * b2.y;
      reinterpret_cast<uint2*>(sC[ty * 4 + 0])[tx] = make_uint2(acc00, acc01);
      reinterpret_cast<uint2*>(sC[ty * 4 + 1])[tx] = make_uint2(acc10, acc11);
      reinterpret_cast<uint2*>(sC[ty * 4 + 2])[tx] = make_uint2(acc20, acc21);
      reinterpret_cast<uint2*>(sC[ty * 4 + 3])[tx] = make_uint2(acc30, acc31);
      asm volatile("" ::: "memory");
    }

    __syncthreads();
    if (tid == 0) {
      long long t1 = clock64();
      d_cyc[0] = static_cast<uint64_t>(t1 - t0);
    }

    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 128) {
      C[idx] = sC[idx >> 5][idx & 31];
    }
  } else if constexpr (THREADS == 256) {
    // 256 threads = 16x16 blocks of 2x2: ZERO __syncthreads(), ZERO Split-K,
    // 8 warps (2 per SM partition), 4 IMADs per (2x LDS.64).
    alignas(16) __shared__ uint32_t sAT[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sB[SMEM_DIM][SMEM_DIM];
    alignas(16) __shared__ uint32_t sC[SMEM_DIM][SMEM_DIM];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 256) {
      int r = idx >> 5;
      int c = idx & 31;
      sAT[c][r] = A[idx];
      sB[r][c] = B[idx];
    }
    __syncthreads();

    const int ty = tid >> 4;  // 0..15 -> rows ty*2..ty*2+1
    const int tx = tid & 15;  // 0..15 -> cols tx*2..tx*2+1

    long long t0 = 0;
    if (tid == 0) t0 = clock64();
    __syncthreads();

#pragma unroll 1
    for (int rep = 0; rep < SMEM_REPS; ++rep) {
      uint32_t acc00 = 0u, acc01 = 0u;
      uint32_t acc10 = 0u, acc11 = 0u;

#pragma unroll
      for (int k = 0; k < SMEM_DIM; ++k) {
        uint2 a2 = reinterpret_cast<const uint2*>(sAT[k])[ty];
        uint2 b2 = reinterpret_cast<const uint2*>(sB[k])[tx];
        acc00 += a2.x * b2.x; acc01 += a2.x * b2.y;
        acc10 += a2.y * b2.x; acc11 += a2.y * b2.y;
      }
      reinterpret_cast<uint2*>(sC[ty * 2 + 0])[tx] = make_uint2(acc00, acc01);
      reinterpret_cast<uint2*>(sC[ty * 2 + 1])[tx] = make_uint2(acc10, acc11);
      asm volatile("" ::: "memory");
    }

    __syncthreads();
    if (tid == 0) {
      long long t1 = clock64();
      d_cyc[0] = static_cast<uint64_t>(t1 - t0);
    }

    for (int idx = tid; idx < SMEM_DIM * SMEM_DIM; idx += 256) {
      C[idx] = sC[idx >> 5][idx & 31];
    }
  } else {
    constexpr int ROWS_PER_THR = (SMEM_DIM * SMEM_DIM) / THREADS;
    constexpr int ROW_STRIDE = THREADS / SMEM_DIM;

    __shared__ uint32_t sA[SMEM_DIM][SMEM_DIM];
    __shared__ uint32_t sB[SMEM_DIM][SMEM_DIM];
    __shared__ uint32_t sC[SMEM_DIM][SMEM_DIM];

    const int tid = threadIdx.x;
    const int r_base = tid >> 5;
    const int c = tid & 31;

#pragma unroll
    for (int i = 0; i < ROWS_PER_THR; ++i) {
      int r = r_base + i * ROW_STRIDE;
      sA[r][c] = A[r * SMEM_DIM + c];
      sB[r][c] = B[r * SMEM_DIM + c];
    }
    __syncthreads();

    long long t0 = 0;
    if (tid == 0) t0 = clock64();
    __syncthreads();

#pragma unroll 1
    for (int rep = 0; rep < SMEM_REPS; ++rep) {
      uint32_t acc[ROWS_PER_THR];
#pragma unroll
      for (int i = 0; i < ROWS_PER_THR; ++i) {
        acc[i] = 0u;
      }
#pragma unroll
      for (int k = 0; k < SMEM_DIM; ++k) {
        uint32_t b = sB[k][c];
#pragma unroll
        for (int i = 0; i < ROWS_PER_THR; ++i) {
          int r = r_base + i * ROW_STRIDE;
          acc[i] += sA[r][k] * b;
        }
      }
#pragma unroll
      for (int i = 0; i < ROWS_PER_THR; ++i) {
        int r = r_base + i * ROW_STRIDE;
        sC[r][c] = acc[i];
      }
      asm volatile("" ::: "memory");
    }

    __syncthreads();
    if (tid == 0) {
      long long t1 = clock64();
      d_cyc[0] = static_cast<uint64_t>(t1 - t0);
    }

#pragma unroll
    for (int i = 0; i < ROWS_PER_THR; ++i) {
      int r = r_base + i * ROW_STRIDE;
      C[r * SMEM_DIM + c] = sC[r][c];
    }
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

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for l1_mlayer (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int M = SMEM_DIM;
    constexpr int K = SMEM_DIM;
    constexpr int N = SMEM_DIM;
    constexpr size_t size_a = static_cast<size_t>(M) * K;
    constexpr size_t size_b = static_cast<size_t>(K) * N;
    constexpr size_t size_c = static_cast<size_t>(M) * N;

    std::vector<uint32_t> h_A(size_a), h_B(size_b), h_C(size_c, 0u);
    for (int i = 0; i < M; ++i) {
      for (int r = 0; r < K; ++r) {
        uint32_t base = static_cast<uint32_t>(i + 1 + r);
        h_A[static_cast<size_t>(i) * K + r] =
            ((i + r) % 31 == 0) ? (0x40000001u + base) : base;
      }
    }
    for (int r = 0; r < K; ++r) {
      for (int j = 0; j < N; ++j) {
        uint32_t base = static_cast<uint32_t>(r + 1 + j);
        h_B[static_cast<size_t>(r) * N + j] =
            ((r + j) % 29 == 0) ? (0x80000003u + base) : base;
      }
    }

    uint32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, size_a * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_B, size_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_C, size_c * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_a * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_b * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
    });

    int smem_threads = SMEM_THREADS;
    if (cli.block_size == 64 || cli.block_size == 128 || cli.block_size == 256 ||
        cli.block_size == 512 || cli.block_size == 1024) {
      smem_threads = cli.block_size;
    }

    auto launch_smem = [&]() {
      if (smem_threads == 64) {
        l1_mlayer_smem_kernel<64><<<1, 64>>>(d_A, d_B, d_C, d_cyc);
      } else if (smem_threads == 128) {
        l1_mlayer_smem_kernel<128><<<1, 128>>>(d_A, d_B, d_C, d_cyc);
      } else if (smem_threads == 256) {
        l1_mlayer_smem_kernel<256><<<1, 256>>>(d_A, d_B, d_C, d_cyc);
      } else if (smem_threads == 1024) {
        l1_mlayer_smem_kernel<1024><<<1, 1024>>>(d_A, d_B, d_C, d_cyc);
      } else {
        l1_mlayer_smem_kernel<512><<<1, 512>>>(d_A, d_B, d_C, d_cyc);
      }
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
      CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size_c * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = size_c;
    if (cli.verify) {
      std::vector<uint32_t> h_ref(size_c, 0u);
      size_t ret = l1_mlayer(h_A.data(), h_B.data(), h_ref.data(), M, K, N);
      vs.mode = "full";
      vs.checked_elements = size_c;
      vs.mismatch_count = (ret == size_c) ? 0 : 1;
      for (size_t idx = 0; idx < size_c; ++idx) {
        if (h_C[idx] != h_ref[idx]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(h_C[idx]) -
                                  static_cast<double>(h_ref[idx]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "l1_mlayer";
    rec.suite = "l1";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "M=32,K=32,N=32,reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * 32ULL * 32ULL;
    rec.flops = 2.0 * static_cast<double>(SMEM_REPS) * 32.0 * 32.0 * 32.0;
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      static_cast<double>(size_a + size_b + size_c) *
                      sizeof(uint32_t);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: 32x32x32 uint32 GEMM resident in 12KB shared memory (block=" +
                std::to_string(smem_threads) + "), 64 reps, clock64()";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int M = 8, K = 16, N = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    M = 8;
    K = 16;
    N = 16;
  } else if (cli.tier == "sm1") {
    M = 128;
    K = 256;
    N = 128;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    M = 1024;
    K = 1024;
    N = 1024;
  } else if (cli.tier == "custom") {
    M = 256;
    K = 256;
    N = 256;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_ov > 0) M = m_ov;
  if (k_ov > 0) K = k_ov;
  if (n_ov > 0) N = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t size_a = static_cast<size_t>(M) * K;
  const size_t size_b = static_cast<size_t>(K) * N;
  const size_t size_c = static_cast<size_t>(M) * N;

  std::vector<uint32_t> h_A(size_a), h_B(size_b), h_C(size_c, 0u);
  for (int i = 0; i < M; ++i) {
    for (int r = 0; r < K; ++r) {
      // Mix small deterministic values and high-bit values to exercise uint32 wrap.
      uint32_t base = static_cast<uint32_t>(i + 1 + r);
      h_A[static_cast<size_t>(i) * K + r] =
          ((i + r) % 31 == 0) ? (0x40000001u + base) : base;
    }
  }
  for (int r = 0; r < K; ++r) {
    for (int j = 0; j < N; ++j) {
      uint32_t base = static_cast<uint32_t>(r + 1 + j);
      h_B[static_cast<size_t>(r) * N + j] =
          ((r + j) % 29 == 0) ? (0x80000003u + base) : base;
    }
  }

  uint32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_a * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_B, size_b * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_C, size_c * sizeof(uint32_t)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_a * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_b * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
  });

  const int tiles_m = (M + BM - 1) / BM;
  const int tiles_n = (N + BN - 1) / BN;
  int blocks = tiles_m * tiles_n;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    l1_mlayer_tiled_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_A, d_B, d_C, M, K, N,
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
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size_c * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = size_c;
  if (cli.verify) {
    const uint64_t work = static_cast<uint64_t>(M) * K * N;
    if (work <= (1ULL << 24)) {
      std::vector<uint32_t> h_ref(size_c, 0u);
      size_t ret = l1_mlayer(h_A.data(), h_B.data(), h_ref.data(), M, K, N);
      vs.mode = "full";
      vs.checked_elements = size_c;
      vs.mismatch_count = (ret == size_c) ? 0 : 1;
      for (size_t idx = 0; idx < size_c; ++idx) {
        if (h_C[idx] != h_ref[idx]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(h_C[idx]) -
                                  static_cast<double>(h_ref[idx]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      // Sample up to 32 rows (evenly spread including first and last rows)
      // using the unmodified l1_mlayer C reference function.
      std::vector<int> rows;
      const int sample_rows = (M < 32) ? M : 32;
      for (int s = 0; s < sample_rows; ++s) {
        int r = (sample_rows == 1) ? 0 : (s * (M - 1)) / (sample_rows - 1);
        if (rows.empty() || rows.back() != r) rows.push_back(r);
      }
      std::vector<uint32_t> ref_row(N, 0u);
      vs.mode = "sampled_rows";
      vs.checked_elements = rows.size() * static_cast<size_t>(N);
      for (int r : rows) {
        l1_mlayer(h_A.data() + static_cast<size_t>(r) * K, h_B.data(),
                  ref_row.data(), 1, K, N);
        const uint32_t* got_row = h_C.data() + static_cast<size_t>(r) * N;
        for (int j = 0; j < N; ++j) {
          if (got_row[j] != ref_row[j]) {
            ++vs.mismatch_count;
            double diff = std::fabs(static_cast<double>(got_row[j]) -
                                    static_cast<double>(ref_row[j]));
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          }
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
  rec.case_id = "l1_mlayer";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "M=" + std::to_string(M) + ",K=" + std::to_string(K) +
                   ",N=" + std::to_string(N);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(M) * N;
  rec.flops = 2.0 * static_cast<double>(M) * K * N;
  rec.bytes_moved =
      static_cast<double>(size_a + size_b + size_c) * sizeof(uint32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(THREADS_PER_BLOCK);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "64x64x16 shared-mem 4x4 reg-tiled; pure UINT32 CUDA Core";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
