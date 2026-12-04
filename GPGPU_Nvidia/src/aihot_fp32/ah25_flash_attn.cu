// ============================================================================
// File: GPGPU_Nvidia/src/aihot_fp32/ah25_flash_attn.cu
// Description:
//     CUDA/HIP benchmark for AH25 FP32/FP16 FlashAttention (Tiled Online Softmax):
//       Q, K, V, O: [B, H, S, Dh]
//     Tracks:
//       - cuda_core      : FP32 tiled online-softmax FlashAttention (TC=0)
//       - cublas_fp32    : cuBLAS/hipBLAS FP32 (TC=0) + FP32 Softmax
//       - cublas_fp16_tc :
//           * NVIDIA: Fused nvcuda::wmma FP16->FP32 FlashAttention (Br=64, Bc=32,
//                     Dh=128, online softmax in FP32, O in registers, zero SxS HBM)
//           * AMD   : hipBLAS GemmStridedBatchedEx FP16->FP32 WMMA + FP32 Softmax
//     Links directly against app/aihot_fp32/ah25_flash_attn/ah25_flash_attn.c
//     (-DAIHOT_NO_MAIN).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#ifndef __HIP_PLATFORM_AMD__
#include <mma.h>
#endif

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int flash_attn_fp32(const float* Q, const float* K, const float* V, float* O,
                    int B, int H, int S, int Dh, float scale, int causal);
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

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
#ifdef __HIP_PLATFORM_AMD__
    v = fmaxf(v, __shfl_xor(v, o));
#else
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
  }
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
#ifdef __HIP_PLATFORM_AMD__
    v += __shfl_xor(v, o);
#else
    v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
  }
  return v;
}

// ----------------------------------------------------------------------------
// 1. Portable FP32 Tiled Online-Softmax FlashAttention (CUDA Core / HIP SP)
//    One warp per query row (bh, i); tiles K, V in blocks of Bc=32 in SMEM.
// ----------------------------------------------------------------------------
constexpr int FP32_WARPS = 4;
constexpr int FP32_BC = 32;

__global__ void flash_attn_fp32_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O, int BH, int S,
                                       int Dh, float scale,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float smem[];
  float* s_K = smem;                            // [FP32_BC, Dh]
  float* s_V = s_K + FP32_BC * Dh;              // [FP32_BC, Dh]
  float* s_P = s_V + FP32_BC * Dh;              // [FP32_WARPS, FP32_BC]

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int bh = blockIdx.y;
  const int row0 = blockIdx.x * FP32_WARPS;
  const int row = row0 + wid;

  const size_t h_off = static_cast<size_t>(bh) * S * Dh;
  const float* Qh = Q + h_off;
  const float* Kh = K + h_off;
  const float* Vh = V + h_off;
  float* Oh = O + h_off;

  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
  const int d_iters = (Dh + 31) >> 5;
  if (row < S) {
    for (int t = 0; t < d_iters; ++t) {
      int d = t * 32 + lane;
      if (d < Dh) q_reg[t] = Qh[static_cast<size_t>(row) * Dh + d];
    }
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;

  for (int j0 = 0; j0 < S; j0 += FP32_BC) {
    const int blk = (j0 + FP32_BC <= S) ? FP32_BC : (S - j0);
    const int kv_elems = blk * Dh;
    for (int idx = tid; idx < kv_elems; idx += blockDim.x) {
      int jj = idx / Dh;
      int d = idx - jj * Dh;
      size_t g = static_cast<size_t>(j0 + jj) * Dh + d;
      s_K[idx] = Kh[g];
      s_V[idx] = Vh[g];
    }
    __syncthreads();

    if (row < S) {
      float m_blk = -FLT_MAX;
      float sc_lane = -FLT_MAX;
      for (int jj = 0; jj < blk; ++jj) {
        float dot = 0.0f;
        const float* kj = s_K + jj * Dh;
        for (int t = 0; t < d_iters; ++t) {
          int d = t * 32 + lane;
          if (d < Dh) dot = fmaf(q_reg[t], kj[d], dot);
        }
        dot = warp_sum(dot) * scale;
        if (lane == jj) sc_lane = dot;
      }
      if (lane < blk) m_blk = sc_lane;
      m_blk = warp_max(m_blk);

      float m_new = fmaxf(m_i, m_blk);
      float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
      float p_lane = (lane < blk) ? __expf(sc_lane - m_new) : 0.0f;
      s_P[wid * FP32_BC + lane] = p_lane;
      float l_blk = warp_sum(p_lane);

      for (int t = 0; t < d_iters; ++t) {
        int d = t * 32 + lane;
        float acc = o_reg[t] * alpha;
        if (d < Dh) {
          for (int jj = 0; jj < blk; ++jj) {
            acc = fmaf(s_P[wid * FP32_BC + jj], s_V[jj * Dh + d], acc);
          }
        }
        o_reg[t] = acc;
      }
      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }
    __syncthreads();
  }

  if (row < S) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int t = 0; t < d_iters; ++t) {
      int d = t * 32 + lane;
      if (d < Dh) Oh[static_cast<size_t>(row) * Dh + d] = o_reg[t] * inv_l;
    }
  }
}

// ----------------------------------------------------------------------------
// 1b. Pure in-SMEM/LDS Single-Block FlashAttention (FP32, clock64, 1 SM/WGP)
//     B=1, H=1, S=64, Dh=32; Q, K, V, O all resident in SMEM/LDS (~33.8 KB).
// ----------------------------------------------------------------------------
constexpr int FA_SMEM_S = 64;
constexpr int FA_SMEM_DH = 32;
constexpr int FA_SMEM_PAD = FA_SMEM_DH + 1;  // +1 padding -> 0 bank conflicts
constexpr int FA_SMEM_ELEMS = FA_SMEM_S * FA_SMEM_DH;  // 2048

__global__ void flash_attn_fp32_smem_kernel(const float* __restrict__ Q,
                                            const float* __restrict__ K,
                                            const float* __restrict__ V,
                                            float* __restrict__ O, float scale,
                                            int reps,
                                            uint64_t* __restrict__ d_cyc) {
  __shared__ float s_Q[FA_SMEM_S][FA_SMEM_PAD];
  __shared__ float s_K[FA_SMEM_S][FA_SMEM_PAD];
  __shared__ float s_V[FA_SMEM_S][FA_SMEM_PAD];
  __shared__ float s_O[FA_SMEM_S][FA_SMEM_PAD];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = bdim >> 5;

  for (int i = tid; i < FA_SMEM_ELEMS; i += bdim) {
    int r = i >> 5;
    int c = i & 31;
    s_Q[r][c] = Q[i];
    s_K[r][c] = K[i];
    s_V[r][c] = V[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float scale_r = scale + static_cast<float>(reps - 1 - rep) * 1e-7f;
    for (int r = wid; r < FA_SMEM_S; r += nwarps) {
      float m_i = -FLT_MAX;
      float l_i = 0.0f;
      float o_acc = 0.0f;

#pragma unroll
      for (int j0 = 0; j0 < FA_SMEM_S; j0 += 32) {
        const int k_row = j0 + lane;
        float score = 0.0f;
#pragma unroll
        for (int d = 0; d < FA_SMEM_DH; ++d) {
          score = fmaf(s_Q[r][d], s_K[k_row][d], score);
        }
        score *= scale_r;

        float m_blk = warp_max(score);
        float m_new = fmaxf(m_i, m_blk);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float p = __expf(score - m_new);
        float l_blk = warp_sum(p);

        o_acc *= alpha;
#pragma unroll
        for (int jj = 0; jj < 32; ++jj) {
#ifdef __HIP_PLATFORM_AMD__
          float pij = __shfl(p, jj);
#else
          float pij = __shfl_sync(0xffffffffu, p, jj);
#endif
          o_acc = fmaf(pij, s_V[j0 + jj][lane], o_acc);
        }
        l_i = l_i * alpha + l_blk;
        m_i = m_new;
      }
      s_O[r][lane] = o_acc / l_i;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;

  for (int i = tid; i < FA_SMEM_ELEMS; i += bdim) {
    int r = i >> 5;
    int c = i & 31;
    O[i] = s_O[r][c];
  }
}

// ----------------------------------------------------------------------------
// 2. NVIDIA Fused Tensor Core FlashAttention Kernel (nvcuda::wmma)
//    Br=64 (4 warps x 16 rows), Bc=32, Dh=128.
//    Q, K, V in FP16; S = Q*K^T & O += P*V on Tensor Core (FP16 -> FP32 acc);
//    Online Softmax in FP32; O stays 100% in registers until epilogue.
// ----------------------------------------------------------------------------
constexpr int FA_BR = 64;
constexpr int FA_BC = 32;
constexpr int FA_DH = 128;
#ifndef __HIP_PLATFORM_AMD__
constexpr int FA_DH_PAD = FA_DH + 8;   // 136 halfs = 272 bytes (16B aligned)
constexpr int FA_BC_PAD = FA_BC + 8;   // 40 floats/halfs

__global__ void __launch_bounds__(128, 2)
flash_attn_wmma_dh128_kernel(const __half* __restrict__ Q,
                                             const __half* __restrict__ K,
                                             const __half* __restrict__ V,
                                             float* __restrict__ O, int S,
                                             float scale) {
  using namespace nvcuda;
  __shared__ __half s_Q[FA_BR][FA_DH_PAD];   // 17,408 B
  __shared__ __half s_K[FA_BC][FA_DH_PAD];   //  8,704 B
  __shared__ __half s_V[FA_BC][FA_DH_PAD];   //  8,704 B
  __shared__ float s_S[FA_BR][FA_BC_PAD];    // 10,240 B (reused for s_P as half)
  // Total static SMEM = 45,056 B (< 48 KB)

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int bh = blockIdx.y;
  const int q_row0 = blockIdx.x * FA_BR;

  const size_t h_off = static_cast<size_t>(bh) * S * FA_DH;
  const __half* Qh = Q + h_off;
  const __half* Kh = K + h_off;
  const __half* Vh = V + h_off;
  float* Oh = O + h_off;

  // Cooperative 128-bit (8 halfs) load of Q tile [64, 128]
  for (int idx = tid; idx < (FA_BR * FA_DH) / 8; idx += 128) {
    int r = idx >> 4;          // 0..63
    int c8 = (idx & 15) << 3;  // 0, 8, ..., 120
    *reinterpret_cast<uint4*>(&s_Q[r][c8]) =
        *reinterpret_cast<const uint4*>(&Qh[static_cast<size_t>(q_row0 + r) * FA_DH + c8]);
  }

  // O accumulators in registers: 8 tiles of 16x16 across Dh=128
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) wmma::fill_fragment(o_frag[t], 0.0f);

  // Per-row online softmax state for this warp's 16 rows
  // For sm_70+ m16n16k16 accumulator fragment:
  //   elements 0,1,4,5 belong to row r0 = lane / 4
  //   elements 2,3,6,7 belong to row r1 = lane / 4 + 8
  float m_row[16];
  float l_row[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    m_row[r] = -FLT_MAX;
    l_row[r] = 0.0f;
  }

  const int frag_r0 = lane >> 2;
  const int frag_r1 = frag_r0 + 8;

  __half* s_P_base = reinterpret_cast<__half*>(&s_S[0][0]);

  for (int j0 = 0; j0 < S; j0 += FA_BC) {
    // Cooperative 128-bit load of K_j and V_j [32, 128]
    for (int idx = tid; idx < (FA_BC * FA_DH) / 8; idx += 128) {
      int r = idx >> 4;          // 0..31
      int c8 = (idx & 15) << 3;  // 0, 8, ..., 120
      size_t g = static_cast<size_t>(j0 + r) * FA_DH + c8;
      *reinterpret_cast<uint4*>(&s_K[r][c8]) =
          *reinterpret_cast<const uint4*>(&Kh[g]);
      *reinterpret_cast<uint4*>(&s_V[r][c8]) =
          *reinterpret_cast<const uint4*>(&Vh[g]);
    }
    __syncthreads();

    // 1. S_ij = Q_i * K_j^T : [16, 128] x [128, 32] -> 2 tiles of [16, 16]
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[2];
    wmma::fill_fragment(s_frag[0], 0.0f);
    wmma::fill_fragment(s_frag[1], 0.0f);

#pragma unroll
    for (int k0 = 0; k0 < FA_DH; k0 += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag0, k_frag1;
      wmma::load_matrix_sync(q_frag, &s_Q[wid * 16][k0], FA_DH_PAD);
      wmma::load_matrix_sync(k_frag0, &s_K[0][k0], FA_DH_PAD);
      wmma::load_matrix_sync(k_frag1, &s_K[16][k0], FA_DH_PAD);
      wmma::mma_sync(s_frag[0], q_frag, k_frag0, s_frag[0]);
      wmma::mma_sync(s_frag[1], q_frag, k_frag1, s_frag[1]);
    }

    wmma::store_matrix_sync(&s_S[wid * 16][0], s_frag[0], FA_BC_PAD, wmma::mem_row_major);
    wmma::store_matrix_sync(&s_S[wid * 16][16], s_frag[1], FA_BC_PAD, wmma::mem_row_major);
    __syncwarp();

    // 2. Warp-local online softmax over 16 rows x 32 cols
    float alpha_r0 = 1.0f;
    float alpha_r1 = 1.0f;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float v = s_S[wid * 16 + r][lane] * scale;
      float m_blk = warp_max(v);
      float m_old = m_row[r];
      float m_new = fmaxf(m_old, m_blk);
      float alpha = (l_row[r] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
      float p = __expf(v - m_new);
      float l_blk = warp_sum(p);
      m_row[r] = m_new;
      l_row[r] = l_row[r] * alpha + l_blk;
      if (r == frag_r0) alpha_r0 = alpha;
      if (r == frag_r1) alpha_r1 = alpha;
      s_P_base[(wid * 16 + r) * FA_BC_PAD + lane] = __float2half(p);
    }
    __syncwarp();

    // 3. Rescale O_acc in registers by alpha
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      o_frag[t].x[0] *= alpha_r0;
      o_frag[t].x[1] *= alpha_r0;
      o_frag[t].x[4] *= alpha_r0;
      o_frag[t].x[5] *= alpha_r0;
      o_frag[t].x[2] *= alpha_r1;
      o_frag[t].x[3] *= alpha_r1;
      o_frag[t].x[6] *= alpha_r1;
      o_frag[t].x[7] *= alpha_r1;
    }

    // 4. O_acc += P_ij * V_j : [16, 32] x [32, 128] -> 8 tiles of [16, 16]
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag0, p_frag1;
    wmma::load_matrix_sync(p_frag0, &s_P_base[(wid * 16) * FA_BC_PAD + 0], FA_BC_PAD);
    wmma::load_matrix_sync(p_frag1, &s_P_base[(wid * 16) * FA_BC_PAD + 16], FA_BC_PAD);

#pragma unroll
    for (int t = 0; t < 8; ++t) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag0, v_frag1;
      wmma::load_matrix_sync(v_frag0, &s_V[0][t * 16], FA_DH_PAD);
      wmma::load_matrix_sync(v_frag1, &s_V[16][t * 16], FA_DH_PAD);
      wmma::mma_sync(o_frag[t], p_frag0, v_frag0, o_frag[t]);
      wmma::mma_sync(o_frag[t], p_frag1, v_frag1, o_frag[t]);
    }
    __syncthreads();
  }

  // Epilogue: normalize O_acc by 1/l_row and write to global memory
  const float inv_l0 = 1.0f / l_row[frag_r0];
  const float inv_l1 = 1.0f / l_row[frag_r1];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    o_frag[t].x[0] *= inv_l0;
    o_frag[t].x[1] *= inv_l0;
    o_frag[t].x[4] *= inv_l0;
    o_frag[t].x[5] *= inv_l0;
    o_frag[t].x[2] *= inv_l1;
    o_frag[t].x[3] *= inv_l1;
    o_frag[t].x[6] *= inv_l1;
    o_frag[t].x[7] *= inv_l1;
    wmma::store_matrix_sync(&Oh[static_cast<size_t>(q_row0 + wid * 16) * FA_DH + t * 16],
                            o_frag[t], FA_DH, wmma::mem_row_major);
  }
}
#endif

// ----------------------------------------------------------------------------
// 3. Softmax & offline FP32->FP16 cast helpers for cuBLAS / hipBLAS paths
// ----------------------------------------------------------------------------
__global__ void row_softmax_scale_kernel(float* __restrict__ S_mat,
                                         __half* __restrict__ P16, int rows,
                                         int S, float scale) {
  __shared__ float s_buf[32];
  __shared__ float s_scalar;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    float* row = S_mat + static_cast<size_t>(r) * S;
    __half* row16 = P16 ? (P16 + static_cast<size_t>(r) * S) : nullptr;

    float lmax = -FLT_MAX;
    for (int j = tid; j < S; j += blockDim.x) {
      float v = row[j] * scale;
      row[j] = v;
      lmax = fmaxf(lmax, v);
    }
    float wm = warp_max(lmax);
    if (lane == 0) s_buf[wid] = wm;
    __syncthreads();
    if (wid == 0) {
      float bm = (lane < nwarps) ? s_buf[lane] : -FLT_MAX;
      bm = warp_max(bm);
      if (lane == 0) s_scalar = bm;
    }
    __syncthreads();
    const float mx = s_scalar;

    float lsum = 0.0f;
    for (int j = tid; j < S; j += blockDim.x) {
      float e = expf(row[j] - mx);
      row[j] = e;
      lsum += e;
    }
    float ws = warp_sum(lsum);
    if (lane == 0) s_buf[wid] = ws;
    __syncthreads();
    if (wid == 0) {
      float bs = (lane < nwarps) ? s_buf[lane] : 0.0f;
      bs = warp_sum(bs);
      if (lane == 0) s_scalar = 1.0f / bs;
    }
    __syncthreads();
    const float inv = s_scalar;
    for (int j = tid; j < S; j += blockDim.x) {
      float p = row[j] * inv;
      row[j] = p;
      if (row16) row16[j] = __float2half(p);
    }
    __syncthreads();
  }
}

__global__ void offline_weight_to_half_kernel(const float* __restrict__ src,
                                              __half* __restrict__ dst,
                                              size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    dst[i] = __float2half(src[i]);
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
    return 1;
  }
  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32" &&
      cli.impl != "cublas_fp16_tc") {
    std::fprintf(stderr, "Unsupported --impl %s for ah25_flash_attn\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    const int B = 1, H = 1, S = FA_SMEM_S, Dh = FA_SMEM_DH, reps = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const size_t qkv_elems = FA_SMEM_ELEMS;
    const size_t bytes = qkv_elems * sizeof(float);
    std::vector<float> h_Q(qkv_elems), h_K(qkv_elems), h_V(qkv_elems), h_O(qkv_elems, 0.0f);
    for (size_t i = 0; i < qkv_elems; ++i) {
      h_Q[i] = static_cast<float>((static_cast<int>((i * 7 + 3) % 13) - 6)) * 0.1f;
      h_K[i] = static_cast<float>((static_cast<int>((i * 11 + 5) % 13) - 6)) * 0.1f;
      h_V[i] = static_cast<float>((static_cast<int>((i * 13 + 1) % 13) - 6)) * 0.1f;
    }
    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, bytes));
    CUDA_CHECK(cudaMalloc(&d_K, bytes));
    CUDA_CHECK(cudaMalloc(&d_V, bytes));
    CUDA_CHECK(cudaMalloc(&d_O, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), bytes, cudaMemcpyHostToDevice));

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : 512;
    for (int i = 0; i < cli.warmup; ++i) {
      flash_attn_fp32_smem_kernel<<<1, smem_threads>>>(d_Q, d_K, d_V, d_O, scale, reps, d_cyc);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      flash_attn_fp32_smem_kernel<<<1, smem_threads>>>(d_Q, d_K, d_V, d_O, scale, reps, d_cyc);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      us_s.push_back(static_cast<double>(ms) * 1000.0);
      uint64_t hc = 0;
      CUDA_CHECK(cudaMemcpy(&hc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_s.push_back(static_cast<double>(hc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    std::sort(us_s.begin(), us_s.end());
    std::sort(cyc_s.begin(), cyc_s.end());
    double med_cyc = cyc_s[cyc_s.size() / 2];
    double sum_us = 0.0; for (double v : us_s) sum_us += v;
    TimingStats timing;
    timing.min_us = us_s.front();
    timing.mean_us = sum_us / static_cast<double>(us_s.size());
    timing.median_us = us_s[us_s.size() / 2];
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_s.size()));
    if (p95_idx > 0) --p95_idx;
    if (p95_idx >= us_s.size()) p95_idx = us_s.size() - 1;
    timing.p95_us = us_s[p95_idx];

    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, bytes, cudaMemcpyDeviceToHost));

    VerifyStats vs;
    vs.total_elements = qkv_elems;
    if (cli.verify) {
      std::vector<float> ref_O(qkv_elems, 0.0f);
      int rc = flash_attn_fp32(h_Q.data(), h_K.data(), h_V.data(), ref_O.data(),
                               B, H, S, Dh, scale, 0);
      vs.mode = "full";
      vs.checked_elements = qkv_elems;
      if (rc != 0) ++vs.mismatch_count;
      for (size_t i = 0; i < qkv_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_O[i]) - static_cast<double>(ref_O[i]));
        double denom = std::fabs(static_cast<double>(ref_O[i]));
        double rel = (denom > 1e-6) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= 1e-4 || rel <= 1e-4)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V)); CUDA_CHECK(cudaFree(d_O));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t work_products =
        2ULL * static_cast<uint64_t>(reps) * static_cast<uint64_t>(B * H) *
        static_cast<uint64_t>(S) * static_cast<uint64_t>(S) * static_cast<uint64_t>(Dh);
    BenchRecord rec;
    rec.case_id = "ah25_flash_attn";
    rec.suite = "aihot_fp32";
    rec.tier = "smem";
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=1,H=1,S=64,Dh=32,REPS=32(SMEM)";
    rec.denom_type = "product";
    rec.denom_count = work_products;
    rec.flops = 2.0 * static_cast<double>(work_products);
    rec.bytes_moved = 4.0 * static_cast<double>(reps) * static_cast<double>(bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = med_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 FP32 FlashAttention (1 SM/WGP, +1 padded, 0 bank conflict)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int B = 1, H = 2, S = 16, Dh = 16;
  if (cli.tier == "upu") {
    B = 1; H = 2; S = 16; Dh = 16;
  } else if (cli.tier == "sm1" || cli.tier == "smem") {
    B = 1; H = 4; S = 32; Dh = 32;
  } else {
    // full tier: matches ah27/ah28 (S=512, H=16, Dh=128) with B=16 -> 17.18G MAC
    B = 16; H = 16; S = 512; Dh = 128;
  }

  const int BH = B * H;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  const size_t qkv_elems = static_cast<size_t>(BH) * S * Dh;
  const size_t s_elems = static_cast<size_t>(BH) * S * S;

  std::vector<float> h_Q(qkv_elems), h_K(qkv_elems), h_V(qkv_elems), h_O(qkv_elems, 0.0f);
  for (size_t i = 0; i < qkv_elems; ++i) {
    h_Q[i] = static_cast<float>((static_cast<int>((i * 7 + 3) % 13) - 6)) * 0.1f;
    h_K[i] = static_cast<float>((static_cast<int>((i * 11 + 5) % 13) - 6)) * 0.1f;
    h_V[i] = static_cast<float>((static_cast<int>((i * 13 + 1) % 13) - 6)) * 0.1f;
  }

  float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
  float *d_S = nullptr;
  __half *d_Q16 = nullptr, *d_K16 = nullptr, *d_V16 = nullptr, *d_P16 = nullptr;

  CUDA_CHECK(cudaMalloc(&d_Q, qkv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_K, qkv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_V, qkv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_O, qkv_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), qkv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), qkv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), qkv_elems * sizeof(float), cudaMemcpyHostToDevice));
  });

  bool use_wmma_fused = false;
#ifndef __HIP_PLATFORM_AMD__
  if (cli.impl == "cublas_fp16_tc" && Dh == FA_DH && (S % FA_BR == 0) && (S % FA_BC == 0)) {
    use_wmma_fused = true;
  }
#endif

  cublasHandle_t handle = nullptr;
  if (cli.impl == "cublas_fp32" || (cli.impl == "cublas_fp16_tc" && !use_wmma_fused)) {
    CUDA_CHECK(cudaMalloc(&d_S, s_elems * sizeof(float)));
    CUBLAS_CHECK(cublasCreate(&handle));
    if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    } else {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      CUDA_CHECK(cudaMalloc(&d_P16, s_elems * sizeof(__half)));
    }
  }

  if (cli.impl == "cublas_fp16_tc") {
    CUDA_CHECK(cudaMalloc(&d_Q16, qkv_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_K16, qkv_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_V16, qkv_elems * sizeof(__half)));
    int b = dev.total_sms * 8;
    offline_weight_to_half_kernel<<<b, 256>>>(d_Q, d_Q16, qkv_elems);
    offline_weight_to_half_kernel<<<b, 256>>>(d_K, d_K16, qkv_elems);
    offline_weight_to_half_kernel<<<b, 256>>>(d_V, d_V16, qkv_elems);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const float alpha = 1.0f, beta0 = 0.0f;
  const size_t fp32_smem = static_cast<size_t>(2 * FP32_BC * Dh + FP32_WARPS * FP32_BC) * sizeof(float);

  auto run_forward = [&](uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      dim3 grid((S + FP32_WARPS - 1) / FP32_WARPS, BH);
      flash_attn_fp32_kernel<<<grid, FP32_WARPS * 32, fp32_smem>>>(
          d_Q, d_K, d_V, d_O, BH, S, Dh, scale, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, S, S, Dh, &alpha, d_K, CUDA_R_32F,
          Dh, static_cast<long long>(S) * Dh, d_Q, CUDA_R_32F, Dh,
          static_cast<long long>(S) * Dh, &beta0, d_S, CUDA_R_32F, S,
          static_cast<long long>(S) * S, BH, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT));
      int sm_blocks = std::min(BH * S, dev.total_sms * 32);
      row_softmax_scale_kernel<<<sm_blocks, (S <= 64 ? 64 : 256)>>>(
          d_S, nullptr, BH * S, S, scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, S, S, &alpha, d_V, CUDA_R_32F,
          Dh, static_cast<long long>(S) * Dh, d_S, CUDA_R_32F, S,
          static_cast<long long>(S) * S, &beta0, d_O, CUDA_R_32F, Dh,
          static_cast<long long>(S) * Dh, BH, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT));
    } else if (use_wmma_fused) {
#ifndef __HIP_PLATFORM_AMD__
      dim3 grid(S / FA_BR, BH);
      flash_attn_wmma_dh128_kernel<<<grid, 128>>>(d_Q16, d_K16, d_V16, d_O, S, scale);
      CUDA_CHECK(cudaGetLastError());
#endif
    } else {
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, S, S, Dh, &alpha, d_K16, CUDA_R_16F,
          Dh, static_cast<long long>(S) * Dh, d_Q16, CUDA_R_16F, Dh,
          static_cast<long long>(S) * Dh, &beta0, d_S, CUDA_R_32F, S,
          static_cast<long long>(S) * S, BH, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      int sm_blocks = std::min(BH * S, dev.total_sms * 32);
      row_softmax_scale_kernel<<<sm_blocks, (S <= 64 ? 64 : 256)>>>(
          d_S, d_P16, BH * S, S, scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, S, S, &alpha, d_V16, CUDA_R_16F,
          Dh, static_cast<long long>(S) * Dh, d_P16, CUDA_R_16F, S,
          static_cast<long long>(S) * S, &beta0, d_O, CUDA_R_32F, Dh,
          static_cast<long long>(S) * Dh, BH, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };

  int active_sms = -1;
  if (!cli.ncu_mode && cli.impl == "cuda_core") {
    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    run_forward(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();
  }

  TimingStats timing;
  if (cli.ncu_mode) {
    run_forward(nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    timing = measure_kernel_us([&]() { run_forward(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, qkv_elems * sizeof(float), cudaMemcpyDeviceToHost));
  });

  // Work products = 2 * B * H * S * S * Dh (QK^T + PV MACs)
  const uint64_t work_products =
      2ULL * static_cast<uint64_t>(BH) * static_cast<uint64_t>(S) *
      static_cast<uint64_t>(S) * static_cast<uint64_t>(Dh);

  VerifyStats vs;
  vs.total_elements = qkv_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 5e-3 : 1e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 5e-3 : 1e-4;
    const int bh_chk = (work_products <= 50000000ULL) ? BH : std::min(BH, 2);
    const size_t chk_elems = static_cast<size_t>(bh_chk) * S * Dh;
    std::vector<float> ref_O(chk_elems, 0.0f);
    int rc = flash_attn_fp32(h_Q.data(), h_K.data(), h_V.data(), ref_O.data(),
                             1, bh_chk, S, Dh, scale, 0);
    vs.mode = (bh_chk == BH) ? "full" : "head_prefix_2";
    vs.checked_elements = chk_elems;
    if (rc != 0) ++vs.mismatch_count;
    for (size_t i = 0; i < chk_elems; ++i) {
      double diff = std::fabs(static_cast<double>(h_O[i]) - static_cast<double>(ref_O[i]));
      double denom = std::fabs(static_cast<double>(ref_O[i]));
      double rel = (denom > 1e-6) ? (diff / denom) : diff;
      if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      if (rel > vs.max_rel_err) vs.max_rel_err = rel;
      if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  if (handle) CUBLAS_CHECK(cublasDestroy(handle));
  cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
  if (d_S) cudaFree(d_S);
  if (d_Q16) cudaFree(d_Q16);
  if (d_K16) cudaFree(d_K16);
  if (d_V16) cudaFree(d_V16);
  if (d_P16) cudaFree(d_P16);

  BenchRecord rec;
  rec.case_id = "ah25_flash_attn";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = (cli.impl == "cublas_fp16_tc") ? "fp16_in_fp32_acc" : "fp32";
  rec.uses_tensor_core_expected = (cli.impl == "cublas_fp16_tc");
  rec.shape_desc = "B=" + std::to_string(B) + ",H=" + std::to_string(H) +
                   ",S=" + std::to_string(S) + ",Dh=" + std::to_string(Dh);
  rec.denom_type = "product";
  rec.denom_count = work_products;
  rec.flops = 2.0 * static_cast<double>(work_products);
  rec.bytes_moved = static_cast<double>(qkv_elems * 4) *
                    ((cli.impl == "cublas_fp16_tc") ? sizeof(__half) : sizeof(float));
  rec.grid_dim = use_wmma_fused ? (std::to_string(S / FA_BR) + "x" + std::to_string(BH))
                                : ((cli.impl == "cuda_core") ? "tiled" : "lib");
  rec.block_dim = use_wmma_fused ? "128" : ((cli.impl == "cuda_core") ? "128" : "lib");
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = use_wmma_fused
                  ? "Fused FlashAttention (nvcuda::wmma FP16->FP32 TC, Br=64, Bc=32, Dh=128, online softmax)"
                  : ((cli.impl == "cublas_fp16_tc")
                         ? "SDPA FP16->FP32 WMMA/TC batched GEMM + FP32 softmax"
                         : ((cli.impl == "cublas_fp32")
                                ? "SDPA FP32 cuBLAS/hipBLAS (TC off) + FP32 softmax"
                                : "Tiled Online-Softmax FlashAttention FP32 (CUDA/HIP Core)"));

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
