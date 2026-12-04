// ============================================================================
// File: app/gpu/aihot_fp32/ah28_mla.cu
// Description:
//     CUDA benchmark for AH28 DeepSeek-V2 MLA Causal Prefill:
//       Down-proj (Wdkv, Wdq, Wkr) -> RMSNorm (ckv, cq) ->
//       Up-proj (Wuk, Wuv, Wuq, Wqr) -> Decoupled RoPE (Qr, Kr) ->
//       Causal Multi-Head Attention (content + rope dot, softmax, PV) -> Wo
//     Links directly against app/aihot_fp32/ah28_mla_prefill/ah28_mla_prefill.c (-DAIHOT_NO_MAIN)
//     as the single source of truth for CPU FP32 causal verification.
//
//     Supports 3 implementations (--impl):
//       - cuda_core      : Hand-written FP32 CUDA Core across all stages
//                          (bank-conflict-free FlashAttention-style tiled Attn)
//       - cublas_fp32    : cuBLAS strictly pedantic FP32 GEMM + strided batched
//                          QK/PV (TF32 disabled) + FP32 Norm/RoPE/Softmax
//       - cublas_fp16_tc : Mixed precision: offline FP16 weights + online FP16
//                          activation cast + Tensor Core GEMM & batched QK/PV;
//                          FP32 Norm/RoPE/Softmax
// ============================================================================

#include "../gpu_bench.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
typedef struct {
  int B, S, D, Dcq, Dckv, H, Dh, Dr, Dv;
  float norm_eps, softmax_scale;
} mla_shape;

typedef struct {
  const float* Wdkv;
  const float* Wuk;
  const float* Wuv;
  const float* Wdq;
  const float* Wuq;
  const float* Wqr;
  const float* Wkr;
  const float* Wo;
  const float* q_gamma;
  const float* kv_gamma;
} mla_weights;

typedef struct {
  float* cq;
  float* Ckv;
  float* Qc;
  float* Qr;
  float* Kc;
  float* Kr;
  float* V;
  float* heads;
  float* scores;
} mla_workspace;

int mla_fp32(const float* X, const mla_weights* w, const mla_shape* p,
             const float* cosv, const float* sinv, mla_workspace* workspace,
             float* Y);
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

// ----------------------------------------------------------------------------
// 1. Hand-written FP32 tiled GEMM (pure CUDA Core, supports --grid-cap)
// ----------------------------------------------------------------------------
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int GEMM_THREADS = (BM / TM) * (BN / TN);  // 256

__global__ void mla_gemm_fp32_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K,
                                     uint32_t* sm_hits) {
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
    const int row_base = (tile_id / tiles_n) * BM;
    const int col_base = (tile_id % tiles_n) * BN;

    float acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r)
#pragma unroll
      for (int c = 0; c < TN; ++c) acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
      for (int idx = tid; idx < BM * BK; idx += GEMM_THREADS) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = row_base + r;
        int gc = k0 + c;
        As[r][c] =
            (gr < M && gc < K) ? A[static_cast<size_t>(gr) * K + gc] : 0.0f;
      }
#pragma unroll
      for (int idx = tid; idx < BK * BN; idx += GEMM_THREADS) {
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
        float ar[TM], br[TN];
#pragma unroll
        for (int r = 0; r < TM; ++r) ar[r] = As[ty * TM + r][kk];
#pragma unroll
        for (int c = 0; c < TN; ++c) br[c] = Bs[kk][tx * TN + c];
#pragma unroll
        for (int r = 0; r < TM; ++r)
#pragma unroll
          for (int c = 0; c < TN; ++c)
            acc[r][c] = fmaf(ar[r], br[c], acc[r][c]);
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
          if (gc < N) C[static_cast<size_t>(gr) * N + gc] = acc[r][c];
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm in-place rows kernel (FP32)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  return v;
}

__global__ void mla_rmsnorm_inplace_kernel(float* __restrict__ x,
                                           const float* __restrict__ gamma,
                                           int rows, int cols, float eps,
                                           uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float warp_buf[32];
  __shared__ float s_inv;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    float* row = x + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
      float v = row[c];
      sum = fmaf(v, v, sum);
    }
    float ws = warp_sum(sum);
    if (lane == 0) warp_buf[wid] = ws;
    __syncthreads();

    if (wid == 0) {
      float bsum = (lane < nwarps) ? warp_buf[lane] : 0.0f;
      bsum = warp_sum(bsum);
      if (lane == 0) s_inv = 1.0f / sqrtf(bsum / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    float inv = s_inv;
    for (int c = tid; c < cols; c += blockDim.x) {
      row[c] = row[c] * inv * gamma[c];
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 3. Decoupled RoPE kernel (adjacent pair layout, matches ah28_mla_prefill.c rope_rows)
// ----------------------------------------------------------------------------
__global__ void mla_rope_kernel(float* __restrict__ x,
                                const float* __restrict__ cosv,
                                const float* __restrict__ sinv, int tokens,
                                int heads, int dr, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int pairs = dr / 2;
  const int total_pairs = tokens * heads * pairs;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  for (int i = idx; i < total_pairs; i += stride) {
    int p = i % pairs;
    int th = i / pairs;
    int h = th % heads;
    int t = th / heads;
    size_t off = (static_cast<size_t>(t) * heads + h) * dr + 2 * p;
    float a = x[off];
    float b = x[off + 1];
    float c = cosv[static_cast<size_t>(t) * pairs + p];
    float s = sinv[static_cast<size_t>(t) * pairs + p];
    x[off] = a * c - b * s;
    x[off + 1] = b * c + a * s;
  }
}

// ----------------------------------------------------------------------------
// 4a. Hand-written Coalesced Bank-Conflict-Free Tiled Causal Attention (FP32)
//     BQ=8, BK=16 (~22 KB smem -> 4x higher SM occupancy, +1 padded strides).
// ----------------------------------------------------------------------------
constexpr int ATTN_BQ = 8;
constexpr int ATTN_BK = 16;
constexpr int ATTN_THREADS = 128;

__global__ void mla_causal_attn_kernel(
    const float* __restrict__ Qc, const float* __restrict__ Qr,
    const float* __restrict__ Kc, const float* __restrict__ Kr,
    const float* __restrict__ V, float* __restrict__ O, int B, int S, int H,
    int Dh, int Dr, int Dv, float scale, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);

  const int dh_p = Dh + 1;
  const int dr_p = Dr + 1;
  const int dv_p = Dv + 1;

  extern __shared__ float smem[];
  float* s_Qc = smem;
  float* s_Qr = s_Qc + ATTN_BQ * dh_p;
  float* s_Kc = s_Qr + ATTN_BQ * dr_p;
  float* s_Kr = s_Kc + ATTN_BK * dh_p;
  float* s_V = s_Kr + ATTN_BK * dr_p;
  float* s_P = s_V + ATTN_BK * dv_p;
  float* s_O = s_P + ATTN_BQ * (ATTN_BK + 1);
  float* s_m = s_O + ATTN_BQ * dv_p;
  float* s_l = s_m + ATTN_BQ;
  float* s_alpha = s_l + ATTN_BQ;

  const int tid = threadIdx.x;
  const int qk_width = H * Dh;
  const int rope_width = H * Dr;
  const int v_width = H * Dv;
  const int q_tiles = (S + ATTN_BQ - 1) / ATTN_BQ;
  const int total_tasks = B * H * q_tiles;

  for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    int qt = task % q_tiles;
    int bh = task / q_tiles;
    int hi = bh % H;
    int bi = bh / H;
    const size_t tok_base = static_cast<size_t>(bi) * S;
    const int q0 = qt * ATTN_BQ;
    const int q_len = (S - q0 < ATTN_BQ) ? (S - q0) : ATTN_BQ;

    for (int idx = tid; idx < q_len * Dh; idx += ATTN_THREADS) {
      int r = idx / Dh;
      int d = idx % Dh;
      s_Qc[r * dh_p + d] =
          Qc[(tok_base + q0 + r) * qk_width + static_cast<size_t>(hi) * Dh + d];
    }
    for (int idx = tid; idx < q_len * Dr; idx += ATTN_THREADS) {
      int r = idx / Dr;
      int d = idx % Dr;
      s_Qr[r * dr_p + d] =
          Qr[(tok_base + q0 + r) * rope_width + static_cast<size_t>(hi) * Dr + d];
    }
    for (int idx = tid; idx < q_len * Dv; idx += ATTN_THREADS) {
      int r = idx / Dv;
      int d = idx % Dv;
      s_O[r * dv_p + d] = 0.0f;
    }
    if (tid < q_len) {
      s_m[tid] = -FLT_MAX;
      s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int k_limit = q0 + q_len;
    for (int k0 = 0; k0 < k_limit; k0 += ATTN_BK) {
      const int k_len = (k_limit - k0 < ATTN_BK) ? (k_limit - k0) : ATTN_BK;

      for (int idx = tid; idx < k_len * Dh; idx += ATTN_THREADS) {
        int k = idx / Dh;
        int d = idx % Dh;
        s_Kc[k * dh_p + d] =
            Kc[(tok_base + k0 + k) * qk_width + static_cast<size_t>(hi) * Dh + d];
      }
      for (int idx = tid; idx < k_len * Dr; idx += ATTN_THREADS) {
        int k = idx / Dr;
        int d = idx % Dr;
        s_Kr[k * dr_p + d] = Kr[(tok_base + k0 + k) * Dr + d];
      }
      for (int idx = tid; idx < k_len * Dv; idx += ATTN_THREADS) {
        int k = idx / Dv;
        int d = idx % Dv;
        s_V[k * dv_p + d] =
            V[(tok_base + k0 + k) * v_width + static_cast<size_t>(hi) * Dv + d];
      }
      __syncthreads();

      // 8x16 = 128 pairs -> exactly 1 thread per (r, k) pair!
      if (tid < q_len * k_len) {
        int r = tid / k_len;
        int k = tid % k_len;
        if (k0 + k > q0 + r) {
          s_P[r * (ATTN_BK + 1) + k] = -FLT_MAX;
        } else {
          const float* qcr = s_Qc + r * dh_p;
          const float* kck = s_Kc + k * dh_p;
          float cdot = 0.0f;
          for (int d = 0; d < Dh; ++d) cdot = fmaf(qcr[d], kck[d], cdot);
          const float* qrr = s_Qr + r * dr_p;
          const float* krk = s_Kr + k * dr_p;
          float rdot = 0.0f;
          for (int d = 0; d < Dr; ++d) rdot = fmaf(qrr[d], krk[d], rdot);
          s_P[r * (ATTN_BK + 1) + k] = (cdot + rdot) * scale;
        }
      }
      __syncthreads();

      if (tid < q_len) {
        int r = tid;
        float m_prev = s_m[r];
        float m_new = m_prev;
        for (int k = 0; k < k_len; ++k) {
          float sc = s_P[r * (ATTN_BK + 1) + k];
          if (sc > m_new) m_new = sc;
        }
        float alpha_r = (m_prev == -FLT_MAX) ? 0.0f : expf(m_prev - m_new);
        float l_new = s_l[r] * alpha_r;
        for (int k = 0; k < k_len; ++k) {
          float p_val = (k0 + k <= q0 + r)
                            ? expf(s_P[r * (ATTN_BK + 1) + k] - m_new)
                            : 0.0f;
          s_P[r * (ATTN_BK + 1) + k] = p_val;
          l_new += p_val;
        }
        s_alpha[r] = alpha_r;
        s_m[r] = m_new;
        s_l[r] = l_new;
      }
      __syncthreads();

      for (int idx = tid; idx < q_len * Dv; idx += ATTN_THREADS) {
        int r = idx / Dv;
        int d = idx % Dv;
        float acc = s_O[r * dv_p + d] * s_alpha[r];
        for (int k = 0; k < k_len; ++k) {
          acc = fmaf(s_P[r * (ATTN_BK + 1) + k], s_V[k * dv_p + d], acc);
        }
        s_O[r * dv_p + d] = acc;
      }
      __syncthreads();
    }

    for (int idx = tid; idx < q_len * Dv; idx += ATTN_THREADS) {
      int r = idx / Dv;
      int d = idx % Dv;
      O[(tok_base + q0 + r) * v_width + static_cast<size_t>(hi) * Dv + d] =
          s_O[r * dv_p + d] / s_l[r];
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 4b. Fused Causal Scale + Mask + Softmax on batched scores [H, S, S]
//     Used with batched cuBLAS QK^T and PV for cublas_fp32 / cublas_fp16_tc.
//     Writes FP32 probabilities in-place to scores (and optionally FP16 to P16).
// ----------------------------------------------------------------------------
__global__ void mla_causal_softmax_kernel(float* __restrict__ scores,
                                          __half* __restrict__ P16, int H,
                                          int S, float scale) {
  __shared__ float warp_buf[32];
  __shared__ float s_scalar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  const int total_rows = H * S;
  for (int row_id = blockIdx.x; row_id < total_rows; row_id += gridDim.x) {
    const int qi = row_id % S;
    const int valid_k = qi + 1;
    float* row = scores + static_cast<size_t>(row_id) * S;
    __half* row16 = P16 ? (P16 + static_cast<size_t>(row_id) * S) : nullptr;

    float lmax = -FLT_MAX;
    for (int j = tid; j < valid_k; j += blockDim.x) {
      float v = row[j] * scale;
      row[j] = v;
      lmax = fmaxf(lmax, v);
    }
    float wm = warp_max(lmax);
    if (lane == 0) warp_buf[wid] = wm;
    __syncthreads();
    if (wid == 0) {
      float bm = (lane < nwarps) ? warp_buf[lane] : -FLT_MAX;
      bm = warp_max(bm);
      if (lane == 0) s_scalar = bm;
    }
    __syncthreads();
    const float tmax = s_scalar;

    float lsum = 0.0f;
    for (int j = tid; j < valid_k; j += blockDim.x) {
      float e = expf(row[j] - tmax);
      row[j] = e;
      lsum += e;
    }
    float ws = warp_sum(lsum);
    if (lane == 0) warp_buf[wid] = ws;
    __syncthreads();
    if (wid == 0) {
      float bs = (lane < nwarps) ? warp_buf[lane] : 0.0f;
      bs = warp_sum(bs);
      if (lane == 0) s_scalar = 1.0f / bs;
    }
    __syncthreads();
    const float inv_sum = s_scalar;

    for (int j = tid; j < S; j += blockDim.x) {
      float p = (j < valid_k) ? (row[j] * inv_sum) : 0.0f;
      row[j] = p;
      if (row16) row16[j] = __float2half(p);
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 5. Cast helpers (offline static weights vs online activations)
// ----------------------------------------------------------------------------
__global__ void offline_weight_to_half_kernel(const float* __restrict__ src,
                                              __half* __restrict__ dst,
                                              size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = idx; i < n; i += stride) dst[i] = __float2half(src[i]);
}

__global__ void act_fp32_to_fp16_kernel(const float* __restrict__ src,
                                        __half* __restrict__ dst, size_t n,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = idx; i < n; i += stride) dst[i] = __float2half(src[i]);
}

uint64_t compute_mla_work_products(const mla_shape& p) {
  uint64_t BS = static_cast<uint64_t>(p.B) * p.S;
  uint64_t D = p.D, Dcq = p.Dcq, Dckv = p.Dckv;
  uint64_t H = p.H, Dh = p.Dh, Dr = p.Dr, Dv = p.Dv;
  uint64_t proj_macs =
      BS * (D * Dckv + Dckv * H * Dh + Dckv * H * Dv + D * Dcq + Dcq * H * Dh +
            Dcq * H * Dr + D * Dr + H * Dv * D);
  uint64_t causal_pairs =
      static_cast<uint64_t>(p.B) * H *
      (static_cast<uint64_t>(p.S) * (p.S + 1) / 2);
  uint64_t attn_macs = causal_pairs * (Dh + Dr + Dv);
  uint64_t scale_ops = causal_pairs;
  uint64_t norm_ops = BS * (3 * Dckv + 3 * Dcq);
  uint64_t rope_ops = BS * (H + 1) * (Dr / 2) * 4;
  return proj_macs + attn_macs + scale_ops + norm_ops + rope_ops;
}

constexpr int MLA_SMEM_S = 16;
constexpr int MLA_SMEM_D = 32;
constexpr int MLA_SMEM_DCQ = 16;
constexpr int MLA_SMEM_DCKV = 16;
constexpr int MLA_SMEM_H = 2;
constexpr int MLA_SMEM_DH = 16;
constexpr int MLA_SMEM_DR = 8;
constexpr int MLA_SMEM_DV = 16;
constexpr int MLA_SMEM_QKW = MLA_SMEM_H * MLA_SMEM_DH;    // 32
constexpr int MLA_SMEM_ROPEW = MLA_SMEM_H * MLA_SMEM_DR;  // 16
constexpr int MLA_SMEM_VW = MLA_SMEM_H * MLA_SMEM_DV;     // 32
constexpr int MLA_SMEM_PAIRS = MLA_SMEM_DR / 2;           // 4
constexpr int MLA_SMEM_THREADS = 256;
constexpr int MLA_SMEM_REPS = 32;

__device__ __forceinline__ void smem_gemm(const float* A, const float* B,
                                          float* C, int M, int N, int K,
                                          int tid) {
  for (int idx = tid; idx < M * N; idx += MLA_SMEM_THREADS) {
    const int r = idx / N;
    const int c = idx - r * N;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc = fmaf(A[r * K + k], B[k * N + c], acc);
    }
    C[idx] = acc;
  }
}

__global__ void mla_fp32_smem_kernel(
    const float* __restrict__ X, const float* __restrict__ Wdkv,
    const float* __restrict__ Wuk, const float* __restrict__ Wuv,
    const float* __restrict__ Wdq, const float* __restrict__ Wuq,
    const float* __restrict__ Wqr, const float* __restrict__ Wkr,
    const float* __restrict__ Wo, const float* __restrict__ qgamma,
    const float* __restrict__ kvgamma, const float* __restrict__ cosv,
    const float* __restrict__ sinv, float* __restrict__ Y, float norm_eps,
    float scale, int reps, uint64_t* __restrict__ d_cyc) {
  __shared__ float s_X[MLA_SMEM_S * MLA_SMEM_D];          // 512
  __shared__ float s_Y[MLA_SMEM_S * MLA_SMEM_D];          // 512
  __shared__ float s_Wdkv[MLA_SMEM_D * MLA_SMEM_DCKV];    // 512
  __shared__ float s_Wuk[MLA_SMEM_DCKV * MLA_SMEM_QKW];   // 512
  __shared__ float s_Wuv[MLA_SMEM_DCKV * MLA_SMEM_VW];    // 512
  __shared__ float s_Wdq[MLA_SMEM_D * MLA_SMEM_DCQ];      // 512
  __shared__ float s_Wuq[MLA_SMEM_DCQ * MLA_SMEM_QKW];    // 512
  __shared__ float s_Wqr[MLA_SMEM_DCQ * MLA_SMEM_ROPEW];  // 256
  __shared__ float s_Wkr[MLA_SMEM_D * MLA_SMEM_DR];       // 256
  __shared__ float s_Wo[MLA_SMEM_VW * MLA_SMEM_D];        // 1024
  __shared__ float s_qg[MLA_SMEM_DCQ];                    // 16
  __shared__ float s_kvg[MLA_SMEM_DCKV];                  // 16
  __shared__ float s_cos[MLA_SMEM_S * MLA_SMEM_PAIRS];    // 64
  __shared__ float s_sin[MLA_SMEM_S * MLA_SMEM_PAIRS];    // 64
  __shared__ float s_Ckv[MLA_SMEM_S * MLA_SMEM_DCKV];     // 256
  __shared__ float s_cq[MLA_SMEM_S * MLA_SMEM_DCQ];       // 256
  __shared__ float s_Qc[MLA_SMEM_S * MLA_SMEM_QKW];       // 512
  __shared__ float s_Kc[MLA_SMEM_S * MLA_SMEM_QKW];       // 512
  __shared__ float s_V[MLA_SMEM_S * MLA_SMEM_VW];         // 512
  __shared__ float s_Qr[MLA_SMEM_S * MLA_SMEM_ROPEW];     // 256
  __shared__ float s_Kr[MLA_SMEM_S * MLA_SMEM_DR];        // 128
  __shared__ float s_heads[MLA_SMEM_S * MLA_SMEM_VW];     // 512
  __shared__ float s_sc[MLA_SMEM_H * MLA_SMEM_S * (MLA_SMEM_S + 1)];  // 544

  const int tid = threadIdx.x;
  for (int i = tid; i < MLA_SMEM_S * MLA_SMEM_D; i += MLA_SMEM_THREADS) s_X[i] = X[i];
  for (int i = tid; i < MLA_SMEM_D * MLA_SMEM_DCKV; i += MLA_SMEM_THREADS) s_Wdkv[i] = Wdkv[i];
  for (int i = tid; i < MLA_SMEM_DCKV * MLA_SMEM_QKW; i += MLA_SMEM_THREADS) s_Wuk[i] = Wuk[i];
  for (int i = tid; i < MLA_SMEM_DCKV * MLA_SMEM_VW; i += MLA_SMEM_THREADS) s_Wuv[i] = Wuv[i];
  for (int i = tid; i < MLA_SMEM_D * MLA_SMEM_DCQ; i += MLA_SMEM_THREADS) s_Wdq[i] = Wdq[i];
  for (int i = tid; i < MLA_SMEM_DCQ * MLA_SMEM_QKW; i += MLA_SMEM_THREADS) s_Wuq[i] = Wuq[i];
  if (tid < MLA_SMEM_DCQ * MLA_SMEM_ROPEW) s_Wqr[tid] = Wqr[tid];
  if (tid < MLA_SMEM_D * MLA_SMEM_DR) s_Wkr[tid] = Wkr[tid];
  for (int i = tid; i < MLA_SMEM_VW * MLA_SMEM_D; i += MLA_SMEM_THREADS) s_Wo[i] = Wo[i];
  if (tid < MLA_SMEM_DCQ) s_qg[tid] = qgamma[tid];
  if (tid < MLA_SMEM_DCKV) s_kvg[tid] = kvgamma[tid];
  if (tid < MLA_SMEM_S * MLA_SMEM_PAIRS) {
    s_cos[tid] = cosv[tid];
    s_sin[tid] = sinv[tid];
  }
  __syncthreads();

  const volatile float* vs_X = s_X;
  volatile float* vs_Y = s_Y;

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps = static_cast<float>(reps - 1 - rep) * 1e-4f;

    // Stage 1: Ckv = X * Wdkv, cq = X * Wdq, Kr = X * Wkr
    {
      const int r = tid / MLA_SMEM_DCKV;
      const int c = tid - r * MLA_SMEM_DCKV;
      float ackv = 0.0f, acq = 0.0f;
      for (int k = 0; k < MLA_SMEM_D; ++k) {
        float xv = vs_X[r * MLA_SMEM_D + k] + eps;
        ackv = fmaf(xv, s_Wdkv[k * MLA_SMEM_DCKV + c], ackv);
        acq = fmaf(xv, s_Wdq[k * MLA_SMEM_DCQ + c], acq);
      }
      s_Ckv[tid] = ackv;
      s_cq[tid] = acq;
    }
    if (tid < MLA_SMEM_S * MLA_SMEM_DR) {
      const int r = tid / MLA_SMEM_DR;
      const int c = tid - r * MLA_SMEM_DR;
      float acc = 0.0f;
      for (int k = 0; k < MLA_SMEM_D; ++k) {
        acc = fmaf(vs_X[r * MLA_SMEM_D + k] + eps, s_Wkr[k * MLA_SMEM_DR + c], acc);
      }
      s_Kr[tid] = acc;
    }
    __syncthreads();

    // Stage 2: RMSNorm on Ckv (16x16) and cq (16x16)
    if (tid < MLA_SMEM_S) {
      float sum_kv = 0.0f, sum_q = 0.0f;
      for (int c = 0; c < MLA_SMEM_DCKV; ++c) {
        float v1 = s_Ckv[tid * MLA_SMEM_DCKV + c];
        float v2 = s_cq[tid * MLA_SMEM_DCQ + c];
        sum_kv = fmaf(v1, v1, sum_kv);
        sum_q = fmaf(v2, v2, sum_q);
      }
      float inv_kv = 1.0f / sqrtf(sum_kv / static_cast<float>(MLA_SMEM_DCKV) + norm_eps);
      float inv_q = 1.0f / sqrtf(sum_q / static_cast<float>(MLA_SMEM_DCQ) + norm_eps);
      for (int c = 0; c < MLA_SMEM_DCKV; ++c) {
        s_Ckv[tid * MLA_SMEM_DCKV + c] *= inv_kv * s_kvg[c];
        s_cq[tid * MLA_SMEM_DCQ + c] *= inv_q * s_qg[c];
      }
    }
    __syncthreads();

    // Stage 3: Up-projections
    smem_gemm(s_Ckv, s_Wuk, s_Kc, MLA_SMEM_S, MLA_SMEM_QKW, MLA_SMEM_DCKV, tid);
    smem_gemm(s_Ckv, s_Wuv, s_V, MLA_SMEM_S, MLA_SMEM_VW, MLA_SMEM_DCKV, tid);
    smem_gemm(s_cq, s_Wuq, s_Qc, MLA_SMEM_S, MLA_SMEM_QKW, MLA_SMEM_DCQ, tid);
    smem_gemm(s_cq, s_Wqr, s_Qr, MLA_SMEM_S, MLA_SMEM_ROPEW, MLA_SMEM_DCQ, tid);
    __syncthreads();

    // Stage 4: Decoupled RoPE on Qr (16*2*4=128 pairs) and Kr (16*1*4=64 pairs)
    if (tid < MLA_SMEM_S * MLA_SMEM_H * MLA_SMEM_PAIRS) {
      int p = tid & 3;
      int th = tid >> 2;
      int h = th & 1;
      int t = th >> 1;
      int off = (t * MLA_SMEM_H + h) * MLA_SMEM_DR + 2 * p;
      float a = s_Qr[off], b = s_Qr[off + 1];
      float cv = s_cos[t * MLA_SMEM_PAIRS + p];
      float sv = s_sin[t * MLA_SMEM_PAIRS + p];
      s_Qr[off] = a * cv - b * sv;
      s_Qr[off + 1] = b * cv + a * sv;
    }
    if (tid >= 128 && tid < 128 + MLA_SMEM_S * MLA_SMEM_PAIRS) {
      int i = tid - 128;
      int p = i & 3;
      int t = i >> 2;
      int off = t * MLA_SMEM_DR + 2 * p;
      float a = s_Kr[off], b = s_Kr[off + 1];
      float cv = s_cos[t * MLA_SMEM_PAIRS + p];
      float sv = s_sin[t * MLA_SMEM_PAIRS + p];
      s_Kr[off] = a * cv - b * sv;
      s_Kr[off + 1] = b * cv + a * sv;
    }
    __syncthreads();

    // Stage 5: Causal Attention (content + rope dot, softmax, PV)
    for (int idx = tid; idx < MLA_SMEM_H * MLA_SMEM_S * MLA_SMEM_S; idx += MLA_SMEM_THREADS) {
      int h = idx >> 8;
      int rem = idx & 255;
      int m = rem >> 4;
      int n = rem & 15;
      if (n <= m) {
        float cdot = 0.0f;
        const int qb = m * MLA_SMEM_QKW + h * MLA_SMEM_DH;
        const int kb = n * MLA_SMEM_QKW + h * MLA_SMEM_DH;
        for (int d = 0; d < MLA_SMEM_DH; ++d) cdot = fmaf(s_Qc[qb + d], s_Kc[kb + d], cdot);
        float rdot = 0.0f;
        const int qrb = m * MLA_SMEM_ROPEW + h * MLA_SMEM_DR;
        const int krb = n * MLA_SMEM_DR;
        for (int d = 0; d < MLA_SMEM_DR; ++d) rdot = fmaf(s_Qr[qrb + d], s_Kr[krb + d], rdot);
        s_sc[(h * MLA_SMEM_S + m) * (MLA_SMEM_S + 1) + n] = (cdot + rdot) * scale;
      }
    }
    __syncthreads();

    if (tid < MLA_SMEM_H * MLA_SMEM_S) {
      const int m = tid & 15;
      float* row = &s_sc[tid * (MLA_SMEM_S + 1)];
      float mx = row[0];
      for (int n = 1; n <= m; ++n) mx = fmaxf(mx, row[n]);
      float sum = 0.0f;
      for (int n = 0; n <= m; ++n) {
        float e = expf(row[n] - mx);
        row[n] = e;
        sum += e;
      }
      float inv = 1.0f / sum;
      for (int n = 0; n <= m; ++n) row[n] *= inv;
    }
    __syncthreads();

    for (int idx = tid; idx < MLA_SMEM_S * MLA_SMEM_VW; idx += MLA_SMEM_THREADS) {
      const int m = idx >> 5;
      const int j = idx & 31;
      const int h = j >> 4;
      const float* row = &s_sc[(h * MLA_SMEM_S + m) * (MLA_SMEM_S + 1)];
      float acc = 0.0f;
      for (int n = 0; n <= m; ++n) {
        acc = fmaf(row[n], s_V[n * MLA_SMEM_VW + j], acc);
      }
      s_heads[idx] = acc;
    }
    __syncthreads();

    // Stage 6: Output projection Y = heads * Wo
    for (int idx = tid; idx < MLA_SMEM_S * MLA_SMEM_D; idx += MLA_SMEM_THREADS) {
      const int r = idx >> 5;
      const int c = idx & 31;
      float acc = 0.0f;
      for (int k = 0; k < MLA_SMEM_VW; ++k) {
        acc = fmaf(s_heads[r * MLA_SMEM_VW + k], s_Wo[k * MLA_SMEM_D + c], acc);
      }
      vs_Y[idx] = acc;
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < MLA_SMEM_S * MLA_SMEM_D; i += MLA_SMEM_THREADS) Y[i] = s_Y[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int s_ov = -1, d_ov = -1, h_ov = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--s" && i + 1 < argc) {
      s_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else if (arg == "--h" && i + 1 < argc) {
      h_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32" &&
      cli.impl != "cublas_fp16_tc") {
    std::fprintf(stderr,
                 "Unsupported --impl %s (use cuda_core | cublas_fp32 | "
                 "cublas_fp16_tc)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    mla_shape p{1, MLA_SMEM_S, MLA_SMEM_D, MLA_SMEM_DCQ, MLA_SMEM_DCKV,
                MLA_SMEM_H, MLA_SMEM_DH, MLA_SMEM_DR, MLA_SMEM_DV, 1e-6f, 0.0f};
    p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(p.Dh + p.Dr));
    const int BS = p.S;
    const int qk_w = MLA_SMEM_QKW, rope_w = MLA_SMEM_ROPEW, v_w = MLA_SMEM_VW;
    const int pairs = MLA_SMEM_PAIRS;

    const size_t sz_x = static_cast<size_t>(BS) * p.D;
    const size_t sz_wdkv = static_cast<size_t>(p.D) * p.Dckv;
    const size_t sz_wuk = static_cast<size_t>(p.Dckv) * qk_w;
    const size_t sz_wuv = static_cast<size_t>(p.Dckv) * v_w;
    const size_t sz_wdq = static_cast<size_t>(p.D) * p.Dcq;
    const size_t sz_wuq = static_cast<size_t>(p.Dcq) * qk_w;
    const size_t sz_wqr = static_cast<size_t>(p.Dcq) * rope_w;
    const size_t sz_wkr = static_cast<size_t>(p.D) * p.Dr;
    const size_t sz_wo = static_cast<size_t>(v_w) * p.D;
    const size_t sz_cs = static_cast<size_t>(BS) * pairs;

    const float w_scale = 0.03125f;
    std::vector<float> h_X(sz_x), h_Y(sz_x, 0.0f);
    std::vector<float> h_Wdkv(sz_wdkv), h_Wuk(sz_wuk), h_Wuv(sz_wuv);
    std::vector<float> h_Wdq(sz_wdq), h_Wuq(sz_wuq), h_Wqr(sz_wqr);
    std::vector<float> h_Wkr(sz_wkr), h_Wo(sz_wo);
    std::vector<float> h_qgamma(p.Dcq), h_kvgamma(p.Dckv);
    std::vector<float> h_cos(sz_cs), h_sin(sz_cs);

    for (size_t i = 0; i < sz_x; ++i) h_X[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    for (size_t i = 0; i < sz_wdkv; ++i) h_Wdkv[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
    for (size_t i = 0; i < sz_wdq; ++i) h_Wdq[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * w_scale;
    for (size_t i = 0; i < sz_wuk; ++i) h_Wuk[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * w_scale;
    for (size_t i = 0; i < sz_wuv; ++i) h_Wuv[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
    for (size_t i = 0; i < sz_wuq; ++i) h_Wuq[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * w_scale;
    for (size_t i = 0; i < sz_wqr; ++i) h_Wqr[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * w_scale;
    for (size_t i = 0; i < sz_wkr; ++i) h_Wkr[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * w_scale;
    for (size_t i = 0; i < sz_wo; ++i) h_Wo[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
    for (int i = 0; i < p.Dcq; ++i) h_qgamma[i] = 1.0f + static_cast<float>(i % 3) * 0.125f;
    for (int i = 0; i < p.Dckv; ++i) h_kvgamma[i] = 1.0f + static_cast<float>(i % 5) * 0.0625f;
    for (int t = 0; t < BS; ++t) {
      for (int pi = 0; pi < pairs; ++pi) {
        float angle = static_cast<float>(t) * std::pow(10000.0f, -static_cast<float>(2 * pi) / p.Dr);
        h_cos[static_cast<size_t>(t) * pairs + pi] = std::cos(angle);
        h_sin[static_cast<size_t>(t) * pairs + pi] = std::sin(angle);
      }
    }

    auto alloc_f = [](size_t n) -> float* {
      float* ptr = nullptr;
      CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
      return ptr;
    };
    float* d_X = alloc_f(sz_x);
    float* d_Y = alloc_f(sz_x);
    float* d_Wdkv = alloc_f(sz_wdkv);
    float* d_Wuk = alloc_f(sz_wuk);
    float* d_Wuv = alloc_f(sz_wuv);
    float* d_Wdq = alloc_f(sz_wdq);
    float* d_Wuq = alloc_f(sz_wuq);
    float* d_Wqr = alloc_f(sz_wqr);
    float* d_Wkr = alloc_f(sz_wkr);
    float* d_Wo = alloc_f(sz_wo);
    float* d_qgamma = alloc_f(p.Dcq);
    float* d_kvgamma = alloc_f(p.Dckv);
    float* d_cos = alloc_f(sz_cs);
    float* d_sin = alloc_f(sz_cs);
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), sz_x * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wdkv, h_Wdkv.data(), sz_wdkv * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wuk, h_Wuk.data(), sz_wuk * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wuv, h_Wuv.data(), sz_wuv * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wdq, h_Wdq.data(), sz_wdq * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wuq, h_Wuq.data(), sz_wuq * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wqr, h_Wqr.data(), sz_wqr * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wkr, h_Wkr.data(), sz_wkr * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wo, h_Wo.data(), sz_wo * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_qgamma, h_qgamma.data(), p.Dcq * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_kvgamma, h_kvgamma.data(), p.Dckv * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      mla_fp32_smem_kernel<<<1, MLA_SMEM_THREADS>>>(
          d_X, d_Wdkv, d_Wuk, d_Wuv, d_Wdq, d_Wuq, d_Wqr, d_Wkr, d_Wo,
          d_qgamma, d_kvgamma, d_cos, d_sin, d_Y, p.norm_eps, p.softmax_scale,
          MLA_SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, sz_x * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = sz_x;
    if (cli.verify) {
      std::vector<float> ref_Y(sz_x, 0.0f);
      std::vector<float> w_cq(BS * p.Dcq), w_ckv(BS * p.Dckv), w_qc(BS * qk_w),
          w_qr(BS * rope_w), w_kc(BS * qk_w), w_kr(BS * p.Dr), w_v(BS * v_w),
          w_heads(BS * v_w), w_scores(p.S);
      mla_weights mw{h_Wdkv.data(), h_Wuk.data(), h_Wuv.data(), h_Wdq.data(),
                     h_Wuq.data(), h_Wqr.data(), h_Wkr.data(), h_Wo.data(),
                     h_qgamma.data(), h_kvgamma.data()};
      mla_workspace ws{w_cq.data(), w_ckv.data(), w_qc.data(), w_qr.data(),
                       w_kc.data(), w_kr.data(), w_v.data(), w_heads.data(),
                       w_scores.data()};
      mla_fp32(h_X.data(), &mw, &p, h_cos.data(), h_sin.data(), &ws, ref_Y.data());
      vs.mode = "full";
      vs.checked_elements = sz_x;
      const double tol_abs = 1e-3, tol_rel = 1e-3;
      for (size_t i = 0; i < sz_x; ++i) {
        double diff = std::fabs(static_cast<double>(h_Y[i]) - static_cast<double>(ref_Y[i]));
        double denom = std::fabs(static_cast<double>(ref_Y[i]));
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

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_Wdkv)); CUDA_CHECK(cudaFree(d_Wuk));
    CUDA_CHECK(cudaFree(d_Wuv)); CUDA_CHECK(cudaFree(d_Wdq));
    CUDA_CHECK(cudaFree(d_Wuq)); CUDA_CHECK(cudaFree(d_Wqr));
    CUDA_CHECK(cudaFree(d_Wkr)); CUDA_CHECK(cudaFree(d_Wo));
    CUDA_CHECK(cudaFree(d_qgamma)); CUDA_CHECK(cudaFree(d_kvgamma));
    CUDA_CHECK(cudaFree(d_cos)); CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t total_products =
        compute_mla_work_products(p) * static_cast<uint64_t>(MLA_SMEM_REPS);
    BenchRecord rec;
    rec.case_id = "ah28_mla";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "S=" + std::to_string(p.S) + ",D=" + std::to_string(p.D) +
                     ",H=" + std::to_string(p.H) + ",reps=" + std::to_string(MLA_SMEM_REPS);
    rec.denom_type = "product";
    rec.denom_count = total_products;
    rec.flops = 2.0 * static_cast<double>(total_products);
    rec.bytes_moved = static_cast<double>(sz_x * 2 + sz_wdkv + sz_wuk + sz_wuv +
                                          sz_wdq + sz_wuq + sz_wqr + sz_wkr + sz_wo) *
                      sizeof(float) * static_cast<double>(MLA_SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(MLA_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident full FP32 DeepSeek-V2 MLA prefill (36.3 KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  mla_shape p{};
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    p = {1, 16, 64, 24, 16, 4, 16, 8, 12, 1e-6f, 0.0f};
  } else if (cli.tier == "sm1") {
    p = {1, 128, 256, 96, 64, 8, 32, 16, 32, 1e-6f, 0.0f};
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    p = {1, 512, 2048, 512, 512, 16, 128, 64, 128, 1e-6f, 0.0f};
  } else {
    p = {1, 128, 512, 128, 128, 8, 64, 32, 64, 1e-6f, 0.0f};
  }
  if (s_ov > 0) p.S = s_ov;
  if (d_ov > 0) p.D = d_ov;
  if (h_ov > 0) p.H = h_ov;
  p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(p.Dh + p.Dr));
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int BS = p.B * p.S;
  const int qk_w = p.H * p.Dh;
  const int rope_w = p.H * p.Dr;
  const int v_w = p.H * p.Dv;
  const int pairs = p.Dr / 2;

  const size_t sz_x = static_cast<size_t>(BS) * p.D;
  const size_t sz_wdkv = static_cast<size_t>(p.D) * p.Dckv;
  const size_t sz_wuk = static_cast<size_t>(p.Dckv) * qk_w;
  const size_t sz_wuv = static_cast<size_t>(p.Dckv) * v_w;
  const size_t sz_wdq = static_cast<size_t>(p.D) * p.Dcq;
  const size_t sz_wuq = static_cast<size_t>(p.Dcq) * qk_w;
  const size_t sz_wqr = static_cast<size_t>(p.Dcq) * rope_w;
  const size_t sz_wkr = static_cast<size_t>(p.D) * p.Dr;
  const size_t sz_wo = static_cast<size_t>(v_w) * p.D;
  const size_t sz_ckv = static_cast<size_t>(BS) * p.Dckv;
  const size_t sz_cq = static_cast<size_t>(BS) * p.Dcq;
  const size_t sz_qc = static_cast<size_t>(BS) * qk_w;
  const size_t sz_qr = static_cast<size_t>(BS) * rope_w;
  const size_t sz_kr = static_cast<size_t>(BS) * p.Dr;
  const size_t sz_v = static_cast<size_t>(BS) * v_w;
  const size_t sz_cs = static_cast<size_t>(BS) * pairs;
  const size_t sz_scores = static_cast<size_t>(p.H) * p.S * p.S;

  const float w_scale =
      (p.D >= 512) ? (0.25f / std::sqrt(static_cast<float>(p.D))) : 0.03125f;
  std::vector<float> h_X(sz_x), h_Y(sz_x, 0.0f);
  std::vector<float> h_Wdkv(sz_wdkv), h_Wuk(sz_wuk), h_Wuv(sz_wuv);
  std::vector<float> h_Wdq(sz_wdq), h_Wuq(sz_wuq), h_Wqr(sz_wqr);
  std::vector<float> h_Wkr(sz_wkr), h_Wo(sz_wo);
  std::vector<float> h_qgamma(p.Dcq), h_kvgamma(p.Dckv);
  std::vector<float> h_cos(sz_cs), h_sin(sz_cs);

  for (size_t i = 0; i < sz_x; ++i)
    h_X[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
  for (size_t i = 0; i < sz_wdkv; ++i)
    h_Wdkv[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
  for (size_t i = 0; i < sz_wdq; ++i)
    h_Wdq[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * w_scale;
  for (size_t i = 0; i < sz_wuk; ++i)
    h_Wuk[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * w_scale;
  for (size_t i = 0; i < sz_wuv; ++i)
    h_Wuv[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
  for (size_t i = 0; i < sz_wuq; ++i)
    h_Wuq[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * w_scale;
  for (size_t i = 0; i < sz_wqr; ++i)
    h_Wqr[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * w_scale;
  for (size_t i = 0; i < sz_wkr; ++i)
    h_Wkr[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * w_scale;
  for (size_t i = 0; i < sz_wo; ++i)
    h_Wo[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * w_scale;
  for (int i = 0; i < p.Dcq; ++i)
    h_qgamma[i] = 1.0f + static_cast<float>(i % 3) * 0.125f;
  for (int i = 0; i < p.Dckv; ++i)
    h_kvgamma[i] = 1.0f + static_cast<float>(i % 5) * 0.0625f;
  for (int t = 0; t < BS; ++t) {
    for (int pi = 0; pi < pairs; ++pi) {
      float angle = static_cast<float>(t % p.S) *
                    std::pow(10000.0f, -static_cast<float>(2 * pi) / p.Dr);
      h_cos[static_cast<size_t>(t) * pairs + pi] = std::cos(angle);
      h_sin[static_cast<size_t>(t) * pairs + pi] = std::sin(angle);
    }
  }

  auto alloc_f = [](size_t n) -> float* {
    float* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    return ptr;
  };
  float* d_X = alloc_f(sz_x);
  float* d_Y = alloc_f(sz_x);
  float* d_Wdkv = alloc_f(sz_wdkv);
  float* d_Wuk = alloc_f(sz_wuk);
  float* d_Wuv = alloc_f(sz_wuv);
  float* d_Wdq = alloc_f(sz_wdq);
  float* d_Wuq = alloc_f(sz_wuq);
  float* d_Wqr = alloc_f(sz_wqr);
  float* d_Wkr = alloc_f(sz_wkr);
  float* d_Wo = alloc_f(sz_wo);
  float* d_qgamma = alloc_f(p.Dcq);
  float* d_kvgamma = alloc_f(p.Dckv);
  float* d_cos = alloc_f(sz_cs);
  float* d_sin = alloc_f(sz_cs);
  float* d_Ckv = alloc_f(sz_ckv);
  float* d_cq = alloc_f(sz_cq);
  float* d_Qc = alloc_f(sz_qc);
  float* d_Qr = alloc_f(sz_qr);
  float* d_Kc = alloc_f(sz_qc);
  float* d_Kr = alloc_f(sz_kr);
  float* d_V = alloc_f(sz_v);
  float* d_heads = alloc_f(sz_v);
  float* d_scores = (cli.impl != "cuda_core") ? alloc_f(sz_scores) : nullptr;

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), sz_x * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wdkv, h_Wdkv.data(), sz_wdkv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wuk, h_Wuk.data(), sz_wuk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wuv, h_Wuv.data(), sz_wuv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wdq, h_Wdq.data(), sz_wdq * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wuq, h_Wuq.data(), sz_wuq * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wqr, h_Wqr.data(), sz_wqr * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wkr, h_Wkr.data(), sz_wkr * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wo, h_Wo.data(), sz_wo * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qgamma, h_qgamma.data(), p.Dcq * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvgamma, h_kvgamma.data(), p.Dckv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
  });

  cublasHandle_t handle = nullptr;
  __half *d_Wdkv16 = nullptr, *d_Wuk16 = nullptr, *d_Wuv16 = nullptr,
         *d_Wdq16 = nullptr, *d_Wuq16 = nullptr, *d_Wqr16 = nullptr,
         *d_Wkr16 = nullptr, *d_Wo16 = nullptr;
  __half *d_X16 = nullptr, *d_Ckv16 = nullptr, *d_cq16 = nullptr,
         *d_Qc16 = nullptr, *d_Qr16 = nullptr, *d_Kc16 = nullptr,
         *d_Kr16 = nullptr, *d_V16 = nullptr, *d_P16 = nullptr,
         *d_heads16 = nullptr;

  if (cli.impl != "cuda_core") {
    CUBLAS_CHECK(cublasCreate(&handle));
    if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    } else {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      auto alloc_h = [](size_t n) -> __half* {
        __half* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(__half)));
        return ptr;
      };
      auto cast_w = [&](const float* src, __half* dst, size_t n) {
        int b = dev.total_sms * 8;
        offline_weight_to_half_kernel<<<b, 256>>>(src, dst, n);
        CUDA_CHECK(cudaGetLastError());
      };
      d_Wdkv16 = alloc_h(sz_wdkv); cast_w(d_Wdkv, d_Wdkv16, sz_wdkv);
      d_Wuk16 = alloc_h(sz_wuk);   cast_w(d_Wuk, d_Wuk16, sz_wuk);
      d_Wuv16 = alloc_h(sz_wuv);   cast_w(d_Wuv, d_Wuv16, sz_wuv);
      d_Wdq16 = alloc_h(sz_wdq);   cast_w(d_Wdq, d_Wdq16, sz_wdq);
      d_Wuq16 = alloc_h(sz_wuq);   cast_w(d_Wuq, d_Wuq16, sz_wuq);
      d_Wqr16 = alloc_h(sz_wqr);   cast_w(d_Wqr, d_Wqr16, sz_wqr);
      d_Wkr16 = alloc_h(sz_wkr);   cast_w(d_Wkr, d_Wkr16, sz_wkr);
      d_Wo16 = alloc_h(sz_wo);     cast_w(d_Wo, d_Wo16, sz_wo);
      d_X16 = alloc_h(sz_x);
      d_Ckv16 = alloc_h(sz_ckv);
      d_cq16 = alloc_h(sz_cq);
      d_Qc16 = alloc_h(sz_qc);
      d_Qr16 = alloc_h(sz_qr);
      d_Kc16 = alloc_h(sz_qc);
      d_Kr16 = alloc_h(sz_kr);
      d_V16 = alloc_h(sz_v);
      d_P16 = alloc_h(sz_scores);
      d_heads16 = alloc_h(sz_v);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  auto cap_blocks = [&](int wanted) -> int {
    int b = wanted;
    if (b > dev.total_sms * 32) b = dev.total_sms * 32;
    if (grid_cap > 0 && b > grid_cap) b = grid_cap;
    return (b < 1) ? 1 : b;
  };

  const float alpha = 1.0f;
  const float beta0 = 0.0f;
  const float beta1 = 1.0f;

  auto run_gemm = [&](int M, int N, int K, const float* A, const __half* A16,
                      const float* B, const __half* B16, float* C,
                      uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
      int b = cap_blocks(tiles);
      mla_gemm_fp32_kernel<<<b, GEMM_THREADS>>>(A, B, C, M, N, K, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
                                &beta0, C, CUDA_R_32F, N,
                                CUBLAS_COMPUTE_32F_PEDANTIC,
                                CUBLAS_GEMM_DEFAULT));
    } else {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                &alpha, B16, CUDA_R_16F, N, A16, CUDA_R_16F, K,
                                &beta0, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };

  auto run_act_cast = [&](const float* src, __half* dst, size_t n,
                          uint32_t* sm_hits) {
    if (cli.impl == "cublas_fp16_tc") {
      int b = cap_blocks(static_cast<int>((n + 255) / 256));
      act_fp32_to_fp16_kernel<<<b, 256>>>(src, dst, n, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    }
  };

  const size_t attn_smem_bytes =
      static_cast<size_t>(ATTN_BQ * (p.Dh + 1) + ATTN_BQ * (p.Dr + 1) +
                          ATTN_BK * (p.Dh + 1) + ATTN_BK * (p.Dr + 1) +
                          ATTN_BK * (p.Dv + 1) + ATTN_BQ * (ATTN_BK + 1) +
                          ATTN_BQ * (p.Dv + 1) + 3 * ATTN_BQ) *
      sizeof(float);
  const int attn_q_tiles = (p.S + ATTN_BQ - 1) / ATTN_BQ;

  auto run_forward = [&](uint32_t* sm_hits) {
    run_act_cast(d_X, d_X16, sz_x, sm_hits);

    // Stage 1: KV down-proj -> RMSNorm -> K/V up-proj
    run_gemm(BS, p.Dckv, p.D, d_X, d_X16, d_Wdkv, d_Wdkv16, d_Ckv, sm_hits);
    mla_rmsnorm_inplace_kernel<<<cap_blocks(BS), (p.Dckv <= 64 ? 64 : 256)>>>(
        d_Ckv, d_kvgamma, BS, p.Dckv, p.norm_eps, sm_hits);
    CUDA_CHECK(cudaGetLastError());
    run_act_cast(d_Ckv, d_Ckv16, sz_ckv, sm_hits);
    run_gemm(BS, qk_w, p.Dckv, d_Ckv, d_Ckv16, d_Wuk, d_Wuk16, d_Kc, sm_hits);
    run_gemm(BS, v_w, p.Dckv, d_Ckv, d_Ckv16, d_Wuv, d_Wuv16, d_V, sm_hits);

    // Stage 2: Q down-proj -> RMSNorm -> Q content/rope up-proj
    run_gemm(BS, p.Dcq, p.D, d_X, d_X16, d_Wdq, d_Wdq16, d_cq, sm_hits);
    mla_rmsnorm_inplace_kernel<<<cap_blocks(BS), (p.Dcq <= 64 ? 64 : 256)>>>(
        d_cq, d_qgamma, BS, p.Dcq, p.norm_eps, sm_hits);
    CUDA_CHECK(cudaGetLastError());
    run_act_cast(d_cq, d_cq16, sz_cq, sm_hits);
    run_gemm(BS, qk_w, p.Dcq, d_cq, d_cq16, d_Wuq, d_Wuq16, d_Qc, sm_hits);
    run_gemm(BS, rope_w, p.Dcq, d_cq, d_cq16, d_Wqr, d_Wqr16, d_Qr, sm_hits);

    // Stage 3: Kr proj + Decoupled RoPE (Qr, Kr)
    run_gemm(BS, p.Dr, p.D, d_X, d_X16, d_Wkr, d_Wkr16, d_Kr, sm_hits);
    mla_rope_kernel<<<cap_blocks((BS * p.H * pairs + 255) / 256), 256>>>(
        d_Qr, d_cos, d_sin, BS, p.H, p.Dr, sm_hits);
    CUDA_CHECK(cudaGetLastError());
    mla_rope_kernel<<<cap_blocks((BS * pairs + 255) / 256), 256>>>(
        d_Kr, d_cos, d_sin, BS, 1, p.Dr, sm_hits);
    CUDA_CHECK(cudaGetLastError());

    // Stage 4: Causal Multi-Head Attention
    if (cli.impl == "cuda_core") {
      int attn_blocks = cap_blocks(p.B * p.H * attn_q_tiles);
      mla_causal_attn_kernel<<<attn_blocks, ATTN_THREADS, attn_smem_bytes>>>(
          d_Qc, d_Qr, d_Kc, d_Kr, d_V, d_heads, p.B, p.S, p.H, p.Dh, p.Dr, p.Dv,
          p.softmax_scale, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      for (int bi = 0; bi < p.B; ++bi) {
        size_t tok = static_cast<size_t>(bi) * p.S;
        const float* qcb = d_Qc + tok * qk_w;
        const float* kcb = d_Kc + tok * qk_w;
        const float* qrb = d_Qr + tok * rope_w;
        const float* krb = d_Kr + tok * p.Dr;
        const float* vb = d_V + tok * v_w;
        float* hb = d_heads + tok * v_w;
        // Content QK^T
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, p.S, p.S, p.Dh, &alpha, kcb,
            CUDA_R_32F, qk_w, p.Dh, qcb, CUDA_R_32F, qk_w, p.Dh, &beta0,
            d_scores, CUDA_R_32F, p.S, static_cast<long long>(p.S) * p.S, p.H,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        // Add shared-Kr RoPE QK^T (strideA = 0)
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, p.S, p.S, p.Dr, &alpha, krb,
            CUDA_R_32F, p.Dr, 0, qrb, CUDA_R_32F, rope_w, p.Dr, &beta1,
            d_scores, CUDA_R_32F, p.S, static_cast<long long>(p.S) * p.S, p.H,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        // Causal scale + mask + softmax (FP32)
        mla_causal_softmax_kernel<<<cap_blocks(p.H * p.S),
                                    (p.S <= 64 ? 64 : 128)>>>(
            d_scores, nullptr, p.H, p.S, p.softmax_scale);
        CUDA_CHECK(cudaGetLastError());
        // PV
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dv, p.S, p.S, &alpha, vb,
            CUDA_R_32F, v_w, p.Dv, d_scores, CUDA_R_32F, p.S,
            static_cast<long long>(p.S) * p.S, &beta0, hb, CUDA_R_32F, v_w,
            p.Dv, p.H, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      }
    } else {
      // cublas_fp16_tc: online FP16 cast for Q/K/V, Tensor Core QK & PV, FP32 Softmax
      run_act_cast(d_Qc, d_Qc16, sz_qc, sm_hits);
      run_act_cast(d_Kc, d_Kc16, sz_qc, sm_hits);
      run_act_cast(d_Qr, d_Qr16, sz_qr, sm_hits);
      run_act_cast(d_Kr, d_Kr16, sz_kr, sm_hits);
      run_act_cast(d_V, d_V16, sz_v, sm_hits);
      for (int bi = 0; bi < p.B; ++bi) {
        size_t tok = static_cast<size_t>(bi) * p.S;
        const __half* qcb = d_Qc16 + tok * qk_w;
        const __half* kcb = d_Kc16 + tok * qk_w;
        const __half* qrb = d_Qr16 + tok * rope_w;
        const __half* krb = d_Kr16 + tok * p.Dr;
        const __half* vb = d_V16 + tok * v_w;
        float* hb = d_heads + tok * v_w;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, p.S, p.S, p.Dh, &alpha, kcb,
            CUDA_R_16F, qk_w, p.Dh, qcb, CUDA_R_16F, qk_w, p.Dh, &beta0,
            d_scores, CUDA_R_32F, p.S, static_cast<long long>(p.S) * p.S, p.H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, p.S, p.S, p.Dr, &alpha, krb,
            CUDA_R_16F, p.Dr, 0, qrb, CUDA_R_16F, rope_w, p.Dr, &beta1,
            d_scores, CUDA_R_32F, p.S, static_cast<long long>(p.S) * p.S, p.H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        mla_causal_softmax_kernel<<<cap_blocks(p.H * p.S),
                                    (p.S <= 64 ? 64 : 128)>>>(
            d_scores, d_P16, p.H, p.S, p.softmax_scale);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dv, p.S, p.S, &alpha, vb,
            CUDA_R_16F, v_w, p.Dv, d_P16, CUDA_R_16F, p.S,
            static_cast<long long>(p.S) * p.S, &beta0, hb, CUDA_R_32F, v_w,
            p.Dv, p.H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
    }

    // Stage 5: Output projection Wo
    run_act_cast(d_heads, d_heads16, sz_v, sm_hits);
    run_gemm(BS, p.D, v_w, d_heads, d_heads16, d_Wo, d_Wo16, d_Y, sm_hits);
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

  TimingStats timing =
      measure_kernel_us([&]() { run_forward(nullptr); }, cli.warmup, cli.iters);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, sz_x * sizeof(float), cudaMemcpyDeviceToHost));
  });

  const uint64_t work_products = compute_mla_work_products(p);
  VerifyStats vs;
  vs.total_elements = sz_x;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 2e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 2e-4;

    const int s_chk =
        (work_products <= 30000000ULL) ? p.S : ((p.S < 16) ? p.S : 16);
    mla_shape chk_p = p;
    chk_p.B = 1;
    chk_p.S = s_chk;

    std::vector<float> ref_cq(static_cast<size_t>(s_chk) * p.Dcq);
    std::vector<float> ref_Ckv(static_cast<size_t>(s_chk) * p.Dckv);
    std::vector<float> ref_Qc(static_cast<size_t>(s_chk) * qk_w);
    std::vector<float> ref_Qr(static_cast<size_t>(s_chk) * rope_w);
    std::vector<float> ref_Kc(static_cast<size_t>(s_chk) * qk_w);
    std::vector<float> ref_Kr(static_cast<size_t>(s_chk) * p.Dr);
    std::vector<float> ref_V(static_cast<size_t>(s_chk) * v_w);
    std::vector<float> ref_heads(static_cast<size_t>(s_chk) * v_w);
    std::vector<float> ref_scores(s_chk);
    std::vector<float> ref_Y(static_cast<size_t>(s_chk) * p.D, 0.0f);

    mla_weights w_ref = {h_Wdkv.data(), h_Wuk.data(), h_Wuv.data(),
                         h_Wdq.data(),  h_Wuq.data(), h_Wqr.data(),
                         h_Wkr.data(),  h_Wo.data(),  h_qgamma.data(),
                         h_kvgamma.data()};
    mla_workspace ws_ref = {ref_cq.data(),    ref_Ckv.data(), ref_Qc.data(),
                            ref_Qr.data(),    ref_Kc.data(),  ref_Kr.data(),
                            ref_V.data(),     ref_heads.data(),
                            ref_scores.data()};

    int rc = mla_fp32(h_X.data(), &w_ref, &chk_p, h_cos.data(), h_sin.data(),
                      &ws_ref, ref_Y.data());
    vs.mode = (s_chk == p.S && p.B == 1) ? "full" : "causal_prefix_16tok";
    vs.checked_elements = static_cast<size_t>(s_chk) * p.D;
    if (rc != 0) ++vs.mismatch_count;
    for (size_t i = 0; i < vs.checked_elements; ++i) {
      double diff = std::fabs(static_cast<double>(h_Y[i]) -
                              static_cast<double>(ref_Y[i]));
      double denom = std::fabs(static_cast<double>(ref_Y[i]));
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
  cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Wdkv); cudaFree(d_Wuk);
  cudaFree(d_Wuv); cudaFree(d_Wdq); cudaFree(d_Wuq); cudaFree(d_Wqr);
  cudaFree(d_Wkr); cudaFree(d_Wo); cudaFree(d_qgamma); cudaFree(d_kvgamma);
  cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_Ckv); cudaFree(d_cq);
  cudaFree(d_Qc); cudaFree(d_Qr); cudaFree(d_Kc); cudaFree(d_Kr);
  cudaFree(d_V); cudaFree(d_heads);
  if (d_scores) cudaFree(d_scores);
  if (d_Wdkv16) {
    cudaFree(d_Wdkv16); cudaFree(d_Wuk16); cudaFree(d_Wuv16); cudaFree(d_Wdq16);
    cudaFree(d_Wuq16); cudaFree(d_Wqr16); cudaFree(d_Wkr16); cudaFree(d_Wo16);
    cudaFree(d_X16); cudaFree(d_Ckv16); cudaFree(d_cq16); cudaFree(d_Qc16);
    cudaFree(d_Qr16); cudaFree(d_Kc16); cudaFree(d_Kr16); cudaFree(d_V16);
    cudaFree(d_P16); cudaFree(d_heads16);
  }

  BenchRecord rec;
  rec.case_id = "ah28_mla";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = (cli.impl == "cublas_fp16_tc") ? "fp16_tc+fp32_norm_sm" : "fp32";
  rec.uses_tensor_core_expected = (cli.impl == "cublas_fp16_tc");
  rec.shape_desc = "S=" + std::to_string(p.S) + ",D=" + std::to_string(p.D) +
                   ",H=" + std::to_string(p.H) + ",W=" +
                   std::to_string(work_products);
  rec.denom_type = "product";
  rec.denom_count = work_products;
  rec.flops = 2.0 * static_cast<double>(work_products);
  rec.bytes_moved =
      static_cast<double>(sz_x * 2 + sz_wdkv + sz_wuk + sz_wuv + sz_wdq +
                          sz_wuq + sz_wqr + sz_wkr + sz_wo) *
      sizeof(float);
  rec.grid_dim = (cli.impl == "cuda_core")
                     ? ("multi(cap=" + std::to_string(grid_cap) + ")")
                     : "multi_lib";
  rec.block_dim = "multi";
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  if (cli.impl == "cuda_core") {
    rec.notes = "full MLA causal prefill (hand-written FP32 GEMM + Norm + RoPE + padded tiled FlashAttn); pure CUDA Core";
  } else if (cli.impl == "cublas_fp32") {
    rec.notes = "projections & batched QK/PV via cuBLAS pedantic FP32 (TF32 off) + FP32 Norm/RoPE/Softmax; pure CUDA Core ceiling";
  } else {
    rec.notes = "mixed precision: offline FP16 weights + online FP16 act cast + Tensor Core GEMM & batched QK/PV; FP32 Norm/RoPE/Softmax";
  }

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
