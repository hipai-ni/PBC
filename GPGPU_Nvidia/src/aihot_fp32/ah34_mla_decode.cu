// ============================================================================
// File: GPGPU_Nvidia/src/aihot_fp32/ah34_mla_decode.cu
// Description:
//     CUDA / HIP benchmark for AH34 DeepSeek-V2/V3 MLA Batch Decode
//     (Online Weight Absorption):
//       Down-proj (Wdkv, Wkr, Wdq) -> RMSNorm / RoPE + KV Cache Append ->
//       Q Up-proj (Wuq, Wqr) + RoPE -> Online Wuk Absorption ->
//       Compressed Latent Attention (Q_abs*C_kv^T + Q_r*K_r^T, Softmax, P*C_kv) ->
//       Wuv Expand -> Wo Output Projection.
//     Links directly against app/aihot_fp32/ah34_mla_decode/ah34_mla_decode.c
//     (-DAIHOT_NO_MAIN) as single source of truth for CPU FP32 verification.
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
  int B, KV_max, kv_len;
  int D, Dcq, Dckv, H, Dh, Dr, Dv;
  float norm_eps, softmax_scale;
} mla_decode_shape;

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
} mla_decode_weights;

typedef struct {
  float* ckv_cache;
  float* kr_cache;
} mla_decode_kv_cache;

typedef struct {
  float* cq;
  float* qc;
  float* q_abs;
  float* qr;
  float* o_lat;
  float* heads;
  float* scores;
} mla_decode_workspace;

int mla_decode_fp32(const float* X, const mla_decode_weights* w,
                    const mla_decode_shape* p, const float* cosv,
                    const float* sinv, mla_decode_kv_cache* cache,
                    mla_decode_workspace* workspace, float* Y);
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

constexpr int BM = 32;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 2;
constexpr int TN = 4;
constexpr int GEMM_THREADS = (BM / TM) * (BN / TN);  // 256

__global__ void mladec_gemm_fp32_kernel(const float* __restrict__ A,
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
    const int row_base = (tile_id / tiles_n) * BM;
    const int col_base = (tile_id % tiles_n) * BN;

    float acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r)
#pragma unroll
      for (int c = 0; c < TN; ++c) acc[r][c] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
      for (int idx = tid; idx < BM * BK; idx += GEMM_THREADS) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = row_base + r;
        int gc = k0 + c;
        As[r][c] = (gr < M && gc < K) ? A[static_cast<size_t>(gr) * K + gc] : 0.0f;
      }
      for (int idx = tid; idx < BK * BN; idx += GEMM_THREADS) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = k0 + r;
        int gc = col_base + c;
        Bs[r][c] = (gr < K && gc < N) ? B[static_cast<size_t>(gr) * N + gc] : 0.0f;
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

__global__ void mladec_rmsnorm_append_kernel(
    const float* __restrict__ src, const float* __restrict__ gamma,
    float* __restrict__ cache, __half* __restrict__ cache16, int B, int KV_max,
    int kv_len, int cols, float eps, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float warp_buf[32];
  __shared__ float s_inv;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int b = blockIdx.x; b < B; b += gridDim.x) {
    const float* row = src + static_cast<size_t>(b) * cols;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
      float v = row[c];
      sum = fmaf(v, v, sum);
    }
    float ws = warp_sum(sum);
    if (lane == 0) warp_buf[wid] = ws;
    __syncthreads();
    if (wid == 0) {
      float bs = (lane < nwarps) ? warp_buf[lane] : 0.0f;
      bs = warp_sum(bs);
      if (lane == 0) s_inv = 1.0f / sqrtf(bs / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    const size_t dst_off =
        (static_cast<size_t>(b) * KV_max + static_cast<size_t>(kv_len)) * cols;
    for (int c = tid; c < cols; c += blockDim.x) {
      float out_v = row[c] * inv * gamma[c];
      cache[dst_off + c] = out_v;
      if (cache16) cache16[dst_off + c] = __float2half(out_v);
    }
    __syncthreads();
  }
}

__global__ void mladec_rmsnorm_inplace_kernel(
    float* __restrict__ x, __half* __restrict__ x16,
    const float* __restrict__ gamma, int rows, int cols, float eps,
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
    __half* row16 = x16 ? (x16 + static_cast<size_t>(r) * cols) : nullptr;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
      float v = row[c];
      sum = fmaf(v, v, sum);
    }
    float ws = warp_sum(sum);
    if (lane == 0) warp_buf[wid] = ws;
    __syncthreads();
    if (wid == 0) {
      float bs = (lane < nwarps) ? warp_buf[lane] : 0.0f;
      bs = warp_sum(bs);
      if (lane == 0) s_inv = 1.0f / sqrtf(bs / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int c = tid; c < cols; c += blockDim.x) {
      float v = row[c] * inv * gamma[c];
      row[c] = v;
      if (row16) row16[c] = __float2half(v);
    }
    __syncthreads();
  }
}

__global__ void mladec_rope_append_kr_kernel(
    const float* __restrict__ kr_in, const float* __restrict__ cosv,
    const float* __restrict__ sinv, float* __restrict__ kr_cache,
    __half* __restrict__ kr_cache16, int B, int KV_max, int kv_len, int dr,
    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int pairs = dr / 2;
  const int total = B * pairs;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    int b = i / pairs;
    int p = i - b * pairs;
    float a = kr_in[static_cast<size_t>(b) * dr + 2 * p];
    float bb = kr_in[static_cast<size_t>(b) * dr + 2 * p + 1];
    float c = cosv[static_cast<size_t>(b) * pairs + p];
    float s = sinv[static_cast<size_t>(b) * pairs + p];
    float r0 = a * c - bb * s;
    float r1 = bb * c + a * s;
    size_t dst =
        (static_cast<size_t>(b) * KV_max + static_cast<size_t>(kv_len)) * dr +
        2 * p;
    kr_cache[dst] = r0;
    kr_cache[dst + 1] = r1;
    if (kr_cache16) {
      kr_cache16[dst] = __float2half(r0);
      kr_cache16[dst + 1] = __float2half(r1);
    }
  }
}

__global__ void mladec_rope_qr_kernel(float* __restrict__ qr,
                                      __half* __restrict__ qr16,
                                      const float* __restrict__ cosv,
                                      const float* __restrict__ sinv, int B,
                                      int H, int dr, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int pairs = dr / 2;
  const int total = B * H * pairs;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    int p = i % pairs;
    int bh = i / pairs;
    int h = bh % H;
    int b = bh / H;
    size_t off = (static_cast<size_t>(b) * H + h) * dr + 2 * p;
    float a = qr[off];
    float bb = qr[off + 1];
    float c = cosv[static_cast<size_t>(b) * pairs + p];
    float s = sinv[static_cast<size_t>(b) * pairs + p];
    float r0 = a * c - bb * s;
    float r1 = bb * c + a * s;
    qr[off] = r0;
    qr[off + 1] = r1;
    if (qr16) {
      qr16[off] = __float2half(r0);
      qr16[off + 1] = __float2half(r1);
    }
  }
}

// Pure FP32 CUDA Core fused: online Wuk absorption + latent attention + Wuv expand
__global__ void mladec_absorb_attn_fp32_kernel(
    const float* __restrict__ Qc, const float* __restrict__ Qr,
    const float* __restrict__ Wuk, const float* __restrict__ Wuv,
    const float* __restrict__ ckv_cache, const float* __restrict__ kr_cache,
    float* __restrict__ heads, int B, int KV_max, int valid_kv, int H, int Dh,
    int Dr, int Dckv, int Dv, float scale, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float smem[];
  float* s_qabs = smem;               // [Dckv]
  float* s_qr = s_qabs + Dckv;        // [Dr]
  float* s_scores = s_qr + Dr;        // [valid_kv]
  float* s_olat = s_scores + valid_kv;// [Dckv]
  __shared__ float s_buf[32];
  __shared__ float s_scalar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const int qk_w = H * Dh;
  const int v_w = H * Dv;

  for (int bh = blockIdx.x; bh < B * H; bh += gridDim.x) {
    const int b = bh / H;
    const int h = bh - b * H;
    const float* qc_h = Qc + static_cast<size_t>(b) * qk_w + h * Dh;
    const float* qr_h = Qr + (static_cast<size_t>(b) * H + h) * Dr;
    const float* ckv_b = ckv_cache + static_cast<size_t>(b) * KV_max * Dckv;
    const float* kr_b = kr_cache + static_cast<size_t>(b) * KV_max * Dr;

    for (int c = tid; c < Dckv; c += blockDim.x) {
      const float* wuk_r = Wuk + static_cast<size_t>(c) * qk_w + h * Dh;
      float acc = 0.0f;
      for (int d = 0; d < Dh; ++d) acc = fmaf(qc_h[d], wuk_r[d], acc);
      s_qabs[c] = acc;
    }
    for (int d = tid; d < Dr; d += blockDim.x) s_qr[d] = qr_h[d];
    __syncthreads();

    float lmax = -FLT_MAX;
    for (int n = tid; n < valid_kv; n += blockDim.x) {
      const float* ckv_n = ckv_b + static_cast<size_t>(n) * Dckv;
      const float* kr_n = kr_b + static_cast<size_t>(n) * Dr;
      float cdot = 0.0f, rdot = 0.0f;
      for (int c = 0; c < Dckv; ++c) cdot = fmaf(s_qabs[c], ckv_n[c], cdot);
      for (int d = 0; d < Dr; ++d) rdot = fmaf(s_qr[d], kr_n[d], rdot);
      float sc = (cdot + rdot) * scale;
      s_scores[n] = sc;
      lmax = fmaxf(lmax, sc);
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
    for (int n = tid; n < valid_kv; n += blockDim.x) {
      float e = expf(s_scores[n] - mx);
      s_scores[n] = e;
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
    for (int n = tid; n < valid_kv; n += blockDim.x) s_scores[n] *= inv;
    __syncthreads();

    for (int c = tid; c < Dckv; c += blockDim.x) {
      float acc = 0.0f;
      for (int n = 0; n < valid_kv; ++n)
        acc = fmaf(s_scores[n], ckv_b[static_cast<size_t>(n) * Dckv + c], acc);
      s_olat[c] = acc;
    }
    __syncthreads();

    float* head_h = heads + static_cast<size_t>(b) * v_w + h * Dv;
    for (int dv = tid; dv < Dv; dv += blockDim.x) {
      float acc = 0.0f;
      for (int c = 0; c < Dckv; ++c)
        acc = fmaf(s_olat[c], Wuv[static_cast<size_t>(c) * v_w + h * Dv + dv], acc);
      head_h[dv] = acc;
    }
    __syncthreads();
  }
}

__global__ void mladec_softmax_kernel(float* __restrict__ scores,
                                      __half* __restrict__ P16, int BH,
                                      int valid_kv, float scale) {
  __shared__ float warp_buf[32];
  __shared__ float s_scalar;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int row_id = blockIdx.x; row_id < BH; row_id += gridDim.x) {
    float* row = scores + static_cast<size_t>(row_id) * valid_kv;
    __half* row16 = P16 ? (P16 + static_cast<size_t>(row_id) * valid_kv) : nullptr;
    float lmax = -FLT_MAX;
    for (int n = tid; n < valid_kv; n += blockDim.x) {
      float v = row[n] * scale;
      row[n] = v;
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
    const float mx = s_scalar;

    float lsum = 0.0f;
    for (int n = tid; n < valid_kv; n += blockDim.x) {
      float e = expf(row[n] - mx);
      row[n] = e;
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
    const float inv = s_scalar;
    for (int n = tid; n < valid_kv; n += blockDim.x) {
      float p = row[n] * inv;
      row[n] = p;
      if (row16) row16[n] = __float2half(p);
    }
    __syncthreads();
  }
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    dst[i] = __float2half(src[i]);
}

__global__ void offline_weight_to_half_kernel(const float* __restrict__ src,
                                              __half* __restrict__ dst,
                                              size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    dst[i] = __float2half(src[i]);
}

uint64_t compute_mla_decode_work_products(const mla_decode_shape& p) {
  uint64_t B = p.B, D = p.D, Dcq = p.Dcq, Dckv = p.Dckv;
  uint64_t H = p.H, Dh = p.Dh, Dr = p.Dr, Dv = p.Dv;
  uint64_t valid_kv = static_cast<uint64_t>(p.kv_len) + 1;
  uint64_t proj_macs = B * (D * Dckv + D * Dr + D * Dcq + Dcq * H * Dh +
                            Dcq * H * Dr + H * Dv * D);
  uint64_t absorb_macs = B * H * (Dckv * Dh + Dckv * Dv);
  uint64_t attn_macs = B * H * valid_kv * (Dckv + Dr + Dckv);
  uint64_t scale_ops = B * H * valid_kv;
  uint64_t norm_ops = B * (3 * Dckv + 3 * Dcq);
  uint64_t rope_ops = B * (H + 1) * (Dr / 2) * 4;
  return proj_macs + absorb_macs + attn_macs + scale_ops + norm_ops + rope_ops;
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
    std::fprintf(stderr, "Unsupported --impl %s for ah34_mla_decode\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  mla_decode_shape p{};
  int default_grid_cap = 0;
  if (cli.tier == "upu" || cli.tier == "smem") {
    p = {4, 32, 31, 64, 24, 16, 4, 16, 8, 12, 1e-6f, 0.0f};
  } else if (cli.tier == "sm1") {
    p = {16, 128, 127, 256, 96, 64, 8, 32, 16, 32, 1e-6f, 0.0f};
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    p = {64, 512, 511, 2048, 512, 512, 16, 128, 64, 128, 1e-6f, 0.0f};
  } else {
    p = {16, 256, 255, 512, 128, 128, 8, 64, 32, 64, 1e-6f, 0.0f};
  }
  p.softmax_scale = 1.0f / std::sqrt(static_cast<float>(p.Dh + p.Dr));
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int qk_w = p.H * p.Dh;
  const int rope_w = p.H * p.Dr;
  const int v_w = p.H * p.Dv;
  const int pairs = p.Dr / 2;
  const int valid_kv = p.kv_len + 1;

  const size_t sz_x = static_cast<size_t>(p.B) * p.D;
  const size_t sz_wdkv = static_cast<size_t>(p.D) * p.Dckv;
  const size_t sz_wuk = static_cast<size_t>(p.Dckv) * qk_w;
  const size_t sz_wuv = static_cast<size_t>(p.Dckv) * v_w;
  const size_t sz_wdq = static_cast<size_t>(p.D) * p.Dcq;
  const size_t sz_wuq = static_cast<size_t>(p.Dcq) * qk_w;
  const size_t sz_wqr = static_cast<size_t>(p.Dcq) * rope_w;
  const size_t sz_wkr = static_cast<size_t>(p.D) * p.Dr;
  const size_t sz_wo = static_cast<size_t>(v_w) * p.D;
  const size_t sz_ckv_cache = static_cast<size_t>(p.B) * p.KV_max * p.Dckv;
  const size_t sz_kr_cache = static_cast<size_t>(p.B) * p.KV_max * p.Dr;
  const size_t sz_ckv_new = static_cast<size_t>(p.B) * p.Dckv;
  const size_t sz_kr_new = static_cast<size_t>(p.B) * p.Dr;
  const size_t sz_cq = static_cast<size_t>(p.B) * p.Dcq;
  const size_t sz_qc = static_cast<size_t>(p.B) * qk_w;
  const size_t sz_qabs = static_cast<size_t>(p.B) * p.H * p.Dckv;
  const size_t sz_qr = static_cast<size_t>(p.B) * rope_w;
  const size_t sz_olat = static_cast<size_t>(p.B) * p.H * p.Dckv;
  const size_t sz_heads = static_cast<size_t>(p.B) * v_w;
  const size_t sz_scores = static_cast<size_t>(p.B) * p.H * valid_kv;
  const size_t sz_cs = static_cast<size_t>(p.B) * pairs;

  const float w_scale =
      (p.D >= 512) ? (0.25f / std::sqrt(static_cast<float>(p.D))) : 0.03125f;
  std::vector<float> h_X(sz_x), h_Y(sz_x, 0.0f);
  std::vector<float> h_Wdkv(sz_wdkv), h_Wuk(sz_wuk), h_Wuv(sz_wuv);
  std::vector<float> h_Wdq(sz_wdq), h_Wuq(sz_wuq), h_Wqr(sz_wqr);
  std::vector<float> h_Wkr(sz_wkr), h_Wo(sz_wo);
  std::vector<float> h_qg(p.Dcq), h_kvg(p.Dckv), h_cos(sz_cs), h_sin(sz_cs);
  std::vector<float> h_ckv_cache(sz_ckv_cache), h_kr_cache(sz_kr_cache);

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
    h_qg[i] = 1.0f + static_cast<float>(i % 3) * 0.125f;
  for (int i = 0; i < p.Dckv; ++i)
    h_kvg[i] = 1.0f + static_cast<float>(i % 5) * 0.0625f;
  for (size_t i = 0; i < sz_ckv_cache; ++i)
    h_ckv_cache[i] = static_cast<float>(static_cast<int>((i * 3 + 1) % 13) - 6) * 0.0625f;
  for (size_t i = 0; i < sz_kr_cache; ++i)
    h_kr_cache[i] = static_cast<float>(static_cast<int>((i * 5 + 2) % 11) - 5) * 0.0625f;
  for (int b = 0; b < p.B; ++b) {
    for (int pi = 0; pi < pairs; ++pi) {
      float angle = static_cast<float>(p.kv_len + b) *
                    std::pow(10000.0f, -static_cast<float>(2 * pi) / p.Dr);
      h_cos[static_cast<size_t>(b) * pairs + pi] = std::cos(angle);
      h_sin[static_cast<size_t>(b) * pairs + pi] = std::sin(angle);
    }
  }

  auto alloc_f = [](size_t n) -> float* {
    float* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    return ptr;
  };
  float *d_X = alloc_f(sz_x), *d_Y = alloc_f(sz_x);
  float *d_Wdkv = alloc_f(sz_wdkv), *d_Wuk = alloc_f(sz_wuk), *d_Wuv = alloc_f(sz_wuv);
  float *d_Wdq = alloc_f(sz_wdq), *d_Wuq = alloc_f(sz_wuq), *d_Wqr = alloc_f(sz_wqr);
  float *d_Wkr = alloc_f(sz_wkr), *d_Wo = alloc_f(sz_wo);
  float *d_qg = alloc_f(p.Dcq), *d_kvg = alloc_f(p.Dckv);
  float *d_cos = alloc_f(sz_cs), *d_sin = alloc_f(sz_cs);
  float *d_ckv_cache = alloc_f(sz_ckv_cache), *d_kr_cache = alloc_f(sz_kr_cache);
  float *d_ckv_new = alloc_f(sz_ckv_new), *d_kr_new = alloc_f(sz_kr_new);
  float *d_cq = alloc_f(sz_cq), *d_qc = alloc_f(sz_qc), *d_qabs = alloc_f(sz_qabs);
  float *d_qr = alloc_f(sz_qr), *d_olat = alloc_f(sz_olat), *d_heads = alloc_f(sz_heads);
  float *d_scores = (cli.impl != "cuda_core") ? alloc_f(sz_scores) : nullptr;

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
    CUDA_CHECK(cudaMemcpy(d_qg, h_qg.data(), p.Dcq * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvg, h_kvg.data(), p.Dckv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), sz_cs * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ckv_cache, h_ckv_cache.data(), sz_ckv_cache * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kr_cache, h_kr_cache.data(), sz_kr_cache * sizeof(float), cudaMemcpyHostToDevice));
  });

  cublasHandle_t handle = nullptr;
  __half *d_Wdkv16 = nullptr, *d_Wuk16 = nullptr, *d_Wuv16 = nullptr,
         *d_Wdq16 = nullptr, *d_Wuq16 = nullptr, *d_Wqr16 = nullptr,
         *d_Wkr16 = nullptr, *d_Wo16 = nullptr;
  __half *d_ckv_cache16 = nullptr, *d_kr_cache16 = nullptr;
  __half *d_X16 = nullptr, *d_cq16 = nullptr, *d_qc16 = nullptr,
         *d_qabs16 = nullptr, *d_qr16 = nullptr, *d_P16 = nullptr,
         *d_olat16 = nullptr, *d_heads16 = nullptr;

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
      auto cast_offline = [&](const float* src, __half* dst, size_t n) {
        int b = dev.total_sms * 8;
        offline_weight_to_half_kernel<<<b, 256>>>(src, dst, n);
        CUDA_CHECK(cudaGetLastError());
      };
      d_Wdkv16 = alloc_h(sz_wdkv); cast_offline(d_Wdkv, d_Wdkv16, sz_wdkv);
      d_Wuk16 = alloc_h(sz_wuk);   cast_offline(d_Wuk, d_Wuk16, sz_wuk);
      d_Wuv16 = alloc_h(sz_wuv);   cast_offline(d_Wuv, d_Wuv16, sz_wuv);
      d_Wdq16 = alloc_h(sz_wdq);   cast_offline(d_Wdq, d_Wdq16, sz_wdq);
      d_Wuq16 = alloc_h(sz_wuq);   cast_offline(d_Wuq, d_Wuq16, sz_wuq);
      d_Wqr16 = alloc_h(sz_wqr);   cast_offline(d_Wqr, d_Wqr16, sz_wqr);
      d_Wkr16 = alloc_h(sz_wkr);   cast_offline(d_Wkr, d_Wkr16, sz_wkr);
      d_Wo16 = alloc_h(sz_wo);     cast_offline(d_Wo, d_Wo16, sz_wo);
      d_ckv_cache16 = alloc_h(sz_ckv_cache); cast_offline(d_ckv_cache, d_ckv_cache16, sz_ckv_cache);
      d_kr_cache16 = alloc_h(sz_kr_cache);   cast_offline(d_kr_cache, d_kr_cache16, sz_kr_cache);
      d_X16 = alloc_h(sz_x);
      d_cq16 = alloc_h(sz_cq);
      d_qc16 = alloc_h(sz_qc);
      d_qabs16 = alloc_h(sz_qabs);
      d_qr16 = alloc_h(sz_qr);
      d_P16 = alloc_h(sz_scores);
      d_olat16 = alloc_h(sz_olat);
      d_heads16 = alloc_h(sz_heads);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  auto cap_blocks = [&](int wanted) -> int {
    int b = wanted;
    if (b > dev.total_sms * 32) b = dev.total_sms * 32;
    if (grid_cap > 0 && b > grid_cap) b = grid_cap;
    return (b < 1) ? 1 : b;
  };

  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  auto run_gemm = [&](int M, int N, int K, const float* A, const __half* A16,
                      const float* B, const __half* B16, float* C,
                      uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
      mladec_gemm_fp32_kernel<<<cap_blocks(tiles), GEMM_THREADS>>>(A, B, C, M, N, K, sm_hits);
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

  auto run_cast = [&](const float* src, __half* dst, size_t n) {
    if (cli.impl == "cublas_fp16_tc") {
      fp32_to_fp16_kernel<<<cap_blocks(static_cast<int>((n + 255) / 256)), 256>>>(src, dst, n);
      CUDA_CHECK(cudaGetLastError());
    }
  };

  const size_t attn_smem =
      static_cast<size_t>(2 * p.Dckv + p.Dr + valid_kv) * sizeof(float);

  auto run_forward = [&](uint32_t* sm_hits) {
    run_cast(d_X, d_X16, sz_x);

    // 1. KV down-proj + RMSNorm + cache append
    run_gemm(p.B, p.Dckv, p.D, d_X, d_X16, d_Wdkv, d_Wdkv16, d_ckv_new, sm_hits);
    mladec_rmsnorm_append_kernel<<<cap_blocks(p.B), (p.Dckv <= 64 ? 64 : 256)>>>(
        d_ckv_new, d_kvg, d_ckv_cache, d_ckv_cache16, p.B, p.KV_max, p.kv_len,
        p.Dckv, p.norm_eps, sm_hits);
    CUDA_CHECK(cudaGetLastError());

    // 2. Kr proj + RoPE + cache append
    run_gemm(p.B, p.Dr, p.D, d_X, d_X16, d_Wkr, d_Wkr16, d_kr_new, sm_hits);
    mladec_rope_append_kr_kernel<<<cap_blocks((p.B * pairs + 255) / 256), 256>>>(
        d_kr_new, d_cos, d_sin, d_kr_cache, d_kr_cache16, p.B, p.KV_max,
        p.kv_len, p.Dr, sm_hits);
    CUDA_CHECK(cudaGetLastError());

    // 3. Q down-proj + RMSNorm + Qc/Qr up-proj + Qr RoPE
    run_gemm(p.B, p.Dcq, p.D, d_X, d_X16, d_Wdq, d_Wdq16, d_cq, sm_hits);
    mladec_rmsnorm_inplace_kernel<<<cap_blocks(p.B), (p.Dcq <= 64 ? 64 : 256)>>>(
        d_cq, d_cq16, d_qg, p.B, p.Dcq, p.norm_eps, sm_hits);
    CUDA_CHECK(cudaGetLastError());
    run_gemm(p.B, qk_w, p.Dcq, d_cq, d_cq16, d_Wuq, d_Wuq16, d_qc, sm_hits);
    run_gemm(p.B, rope_w, p.Dcq, d_cq, d_cq16, d_Wqr, d_Wqr16, d_qr, sm_hits);
    mladec_rope_qr_kernel<<<cap_blocks((p.B * p.H * pairs + 255) / 256), 256>>>(
        d_qr, d_qr16, d_cos, d_sin, p.B, p.H, p.Dr, sm_hits);
    CUDA_CHECK(cudaGetLastError());

    // 4. Online weight absorption + compressed latent attention + Wuv expand
    if (cli.impl == "cuda_core") {
      mladec_absorb_attn_fp32_kernel<<<cap_blocks(p.B * p.H),
                                       (valid_kv <= 64 ? 64 : 256), attn_smem>>>(
          d_qc, d_qr, d_Wuk, d_Wuv, d_ckv_cache, d_kr_cache, d_heads, p.B,
          p.KV_max, valid_kv, p.H, p.Dh, p.Dr, p.Dckv, p.Dv, p.softmax_scale,
          sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, p.Dckv, p.B, p.Dh, &alpha, d_Wuk,
          CUDA_R_32F, qk_w, p.Dh, d_qc, CUDA_R_32F, qk_w, p.Dh, &beta0, d_qabs,
          CUDA_R_32F, p.H * p.Dckv, p.Dckv, p.H, CUBLAS_COMPUTE_32F_PEDANTIC,
          CUBLAS_GEMM_DEFAULT));
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, p.H, p.Dckv, &alpha,
          d_ckv_cache, CUDA_R_32F, p.Dckv,
          static_cast<long long>(p.KV_max) * p.Dckv, d_qabs, CUDA_R_32F, p.Dckv,
          static_cast<long long>(p.H) * p.Dckv, &beta0, d_scores, CUDA_R_32F,
          valid_kv, static_cast<long long>(p.H) * valid_kv, p.B,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, p.H, p.Dr, &alpha,
          d_kr_cache, CUDA_R_32F, p.Dr,
          static_cast<long long>(p.KV_max) * p.Dr, d_qr, CUDA_R_32F, p.Dr,
          static_cast<long long>(p.H) * p.Dr, &beta1, d_scores, CUDA_R_32F,
          valid_kv, static_cast<long long>(p.H) * valid_kv, p.B,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      mladec_softmax_kernel<<<cap_blocks(p.B * p.H),
                              (valid_kv <= 64 ? 64 : 256)>>>(
          d_scores, nullptr, p.B * p.H, valid_kv, p.softmax_scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dckv, p.H, valid_kv, &alpha,
          d_ckv_cache, CUDA_R_32F, p.Dckv,
          static_cast<long long>(p.KV_max) * p.Dckv, d_scores, CUDA_R_32F,
          valid_kv, static_cast<long long>(p.H) * valid_kv, &beta0, d_olat,
          CUDA_R_32F, p.Dckv, static_cast<long long>(p.H) * p.Dckv, p.B,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dv, p.B, p.Dckv, &alpha, d_Wuv,
          CUDA_R_32F, v_w, p.Dv, d_olat, CUDA_R_32F, p.H * p.Dckv, p.Dckv,
          &beta0, d_heads, CUDA_R_32F, v_w, p.Dv, p.H,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    } else {
      run_cast(d_qc, d_qc16, sz_qc);
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, p.Dckv, p.B, p.Dh, &alpha, d_Wuk16,
          CUDA_R_16F, qk_w, p.Dh, d_qc16, CUDA_R_16F, qk_w, p.Dh, &beta0,
          d_qabs, CUDA_R_32F, p.H * p.Dckv, p.Dckv, p.H, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      run_cast(d_qabs, d_qabs16, sz_qabs);
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, p.H, p.Dckv, &alpha,
          d_ckv_cache16, CUDA_R_16F, p.Dckv,
          static_cast<long long>(p.KV_max) * p.Dckv, d_qabs16, CUDA_R_16F,
          p.Dckv, static_cast<long long>(p.H) * p.Dckv, &beta0, d_scores,
          CUDA_R_32F, valid_kv, static_cast<long long>(p.H) * valid_kv, p.B,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, p.H, p.Dr, &alpha,
          d_kr_cache16, CUDA_R_16F, p.Dr,
          static_cast<long long>(p.KV_max) * p.Dr, d_qr16, CUDA_R_16F, p.Dr,
          static_cast<long long>(p.H) * p.Dr, &beta1, d_scores, CUDA_R_32F,
          valid_kv, static_cast<long long>(p.H) * valid_kv, p.B,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      mladec_softmax_kernel<<<cap_blocks(p.B * p.H),
                              (valid_kv <= 64 ? 64 : 256)>>>(
          d_scores, d_P16, p.B * p.H, valid_kv, p.softmax_scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dckv, p.H, valid_kv, &alpha,
          d_ckv_cache16, CUDA_R_16F, p.Dckv,
          static_cast<long long>(p.KV_max) * p.Dckv, d_P16, CUDA_R_16F,
          valid_kv, static_cast<long long>(p.H) * valid_kv, &beta0, d_olat,
          CUDA_R_32F, p.Dckv, static_cast<long long>(p.H) * p.Dckv, p.B,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      run_cast(d_olat, d_olat16, sz_olat);
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, p.Dv, p.B, p.Dckv, &alpha, d_Wuv16,
          CUDA_R_16F, v_w, p.Dv, d_olat16, CUDA_R_16F, p.H * p.Dckv, p.Dckv,
          &beta0, d_heads, CUDA_R_32F, v_w, p.Dv, p.H, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // 5. Output projection Wo
    run_cast(d_heads, d_heads16, sz_heads);
    run_gemm(p.B, p.D, v_w, d_heads, d_heads16, d_Wo, d_Wo16, d_Y, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, sz_x * sizeof(float), cudaMemcpyDeviceToHost));
  });

  const uint64_t work_products = compute_mla_decode_work_products(p);
  VerifyStats vs;
  vs.total_elements = sz_x;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 2e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 2e-4;
    const int b_chk = (work_products <= 30000000ULL) ? p.B : ((p.B < 4) ? p.B : 4);
    mla_decode_shape chk_p = p;
    chk_p.B = b_chk;

    std::vector<float> ref_ckv(h_ckv_cache.begin(),
                               h_ckv_cache.begin() + static_cast<size_t>(b_chk) * p.KV_max * p.Dckv);
    std::vector<float> ref_kr(h_kr_cache.begin(),
                              h_kr_cache.begin() + static_cast<size_t>(b_chk) * p.KV_max * p.Dr);
    std::vector<float> r_cq(static_cast<size_t>(b_chk) * p.Dcq);
    std::vector<float> r_qc(static_cast<size_t>(b_chk) * qk_w);
    std::vector<float> r_qabs(static_cast<size_t>(b_chk) * p.H * p.Dckv);
    std::vector<float> r_qr(static_cast<size_t>(b_chk) * rope_w);
    std::vector<float> r_olat(static_cast<size_t>(b_chk) * p.H * p.Dckv);
    std::vector<float> r_heads(static_cast<size_t>(b_chk) * v_w);
    std::vector<float> r_scores(p.KV_max);
    std::vector<float> ref_Y(static_cast<size_t>(b_chk) * p.D, 0.0f);

    mla_decode_weights w_ref = {h_Wdkv.data(), h_Wuk.data(), h_Wuv.data(),
                                h_Wdq.data(),  h_Wuq.data(), h_Wqr.data(),
                                h_Wkr.data(),  h_Wo.data(),  h_qg.data(),
                                h_kvg.data()};
    mla_decode_kv_cache c_ref = {ref_ckv.data(), ref_kr.data()};
    mla_decode_workspace ws_ref = {r_cq.data(),    r_qc.data(),    r_qabs.data(),
                                   r_qr.data(),    r_olat.data(),  r_heads.data(),
                                   r_scores.data()};
    int rc = mla_decode_fp32(h_X.data(), &w_ref, &chk_p, h_cos.data(), h_sin.data(),
                             &c_ref, &ws_ref, ref_Y.data());
    vs.mode = (b_chk == p.B) ? "full" : "batch_prefix_4";
    vs.checked_elements = static_cast<size_t>(b_chk) * p.D;
    if (rc != 0) ++vs.mismatch_count;
    for (size_t i = 0; i < vs.checked_elements; ++i) {
      double diff = std::fabs(static_cast<double>(h_Y[i]) - static_cast<double>(ref_Y[i]));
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
  cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Wdkv); cudaFree(d_Wuk); cudaFree(d_Wuv);
  cudaFree(d_Wdq); cudaFree(d_Wuq); cudaFree(d_Wqr); cudaFree(d_Wkr); cudaFree(d_Wo);
  cudaFree(d_qg); cudaFree(d_kvg); cudaFree(d_cos); cudaFree(d_sin);
  cudaFree(d_ckv_cache); cudaFree(d_kr_cache); cudaFree(d_ckv_new); cudaFree(d_kr_new);
  cudaFree(d_cq); cudaFree(d_qc); cudaFree(d_qabs); cudaFree(d_qr);
  cudaFree(d_olat); cudaFree(d_heads);
  if (d_scores) cudaFree(d_scores);
  if (d_Wdkv16) {
    cudaFree(d_Wdkv16); cudaFree(d_Wuk16); cudaFree(d_Wuv16); cudaFree(d_Wdq16);
    cudaFree(d_Wuq16); cudaFree(d_Wqr16); cudaFree(d_Wkr16); cudaFree(d_Wo16);
    cudaFree(d_ckv_cache16); cudaFree(d_kr_cache16);
    cudaFree(d_X16); cudaFree(d_cq16); cudaFree(d_qc16); cudaFree(d_qabs16);
    cudaFree(d_qr16); cudaFree(d_P16); cudaFree(d_olat16); cudaFree(d_heads16);
  }

  BenchRecord rec;
  rec.case_id = "ah34_mla_decode";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = (cli.impl == "cublas_fp16_tc") ? "fp16_tc+fp32_norm_sm" : "fp32";
  rec.uses_tensor_core_expected = (cli.impl == "cublas_fp16_tc");
  rec.shape_desc = "B=" + std::to_string(p.B) + ",KV=" + std::to_string(valid_kv) +
                   ",D=" + std::to_string(p.D) + ",H=" + std::to_string(p.H) +
                   ",W=" + std::to_string(work_products);
  rec.denom_type = "product";
  rec.denom_count = work_products;
  rec.flops = 2.0 * static_cast<double>(work_products);
  rec.bytes_moved =
      static_cast<double>(sz_x * 2 + sz_wdkv + sz_wuk + sz_wuv + sz_wdq +
                          sz_wuq + sz_wqr + sz_wkr + sz_wo + sz_ckv_cache +
                          sz_kr_cache) *
      sizeof(float);
  rec.grid_dim = (cli.impl == "cuda_core") ? "multi" : "multi_lib";
  rec.block_dim = "multi";
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = (cli.impl == "cublas_fp16_tc")
                  ? "MLA Batch Decode (online absorption): FP16 TC projections & latent attn + FP32 Norm/RoPE/Softmax"
                  : ((cli.impl == "cublas_fp32")
                         ? "MLA Batch Decode (online absorption): cuBLAS pedantic FP32 (TC off)"
                         : "MLA Batch Decode (online absorption): pure FP32 CUDA Core");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
