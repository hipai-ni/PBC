// ============================================================================
// File: app/gpu/aihot_fp32/ah27_mha_prefill.cu
// Description:
//     CUDA benchmark for AH27 Multi-Head Attention Causal Prefill (FP32 / FP16 TC):
//       Q/K/V projections -> K/V cache write -> causal QK + softmax + PV -> Wo.
//     Tracks:
//       - cuda_core      : tiled FP32 GEMM + FP32 causal attention (TC=0)
//       - cublas_fp32    : cuBLAS SGEMM / StridedBatched (TC=0) + causal softmax
//       - cublas_fp16_tc : cuBLAS GemmEx FP16->FP32 (TC) + FP32 causal softmax
//     Note: ah27_mha_prefill.c mha_prefill_fp32 uses C99 VLAs rejected by MSVC
//     cl.exe, so an exact heap-backed mirror of lines 18-90 is included here.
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

// Verbatim heap-backed mirror of app/aihot_fp32/ah27_mha_prefill/ah27_mha_prefill.c lines 18-90
void ref_mha_prefill_fp32(const float* x, const float* wq, const float* wk,
                          const float* wv, const float* wo, float* k_cache,
                          float* v_cache, float* y, int seq_len, int d_model,
                          int num_heads, int kv_max, float score_scale) {
  const int head_dim = d_model / num_heads;
  std::vector<float> q(static_cast<size_t>(seq_len) * d_model);
  std::vector<float> attn(static_cast<size_t>(seq_len) * d_model);
  std::vector<float> scores(seq_len);

  for (int m = 0; m < seq_len; ++m) {
    for (int j = 0; j < d_model; ++j) {
      float aq = 0.f, ak = 0.f, av = 0.f;
      for (int i = 0; i < d_model; ++i) {
        const float xi = x[m * d_model + i];
        aq += xi * wq[i * d_model + j];
        ak += xi * wk[i * d_model + j];
        av += xi * wv[i * d_model + j];
      }
      const int ci = ((j / head_dim) * kv_max + m) * head_dim + j % head_dim;
      q[m * d_model + j] = aq;
      k_cache[ci] = ak;
      v_cache[ci] = av;
    }
  }

  for (int m = 0; m < seq_len; ++m) {
    for (int h = 0; h < num_heads; ++h) {
      float max_score = -INFINITY, sum = 0.f;
      for (int n = 0; n <= m; ++n) {
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q[m * d_model + h * head_dim + d] *
                 k_cache[(h * kv_max + n) * head_dim + d];
        }
        scores[n] = dot * score_scale;
        max_score = fmaxf(max_score, scores[n]);
      }
      for (int n = 0; n <= m; ++n) {
        scores[n] = expf(scores[n] - max_score);
        sum += scores[n];
      }
      for (int n = 0; n <= m; ++n) scores[n] /= sum;
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.f;
        for (int n = 0; n <= m; ++n) {
          acc += scores[n] * v_cache[(h * kv_max + n) * head_dim + d];
        }
        attn[m * d_model + h * head_dim + d] = acc;
      }
    }
  }

  for (int m = 0; m < seq_len; ++m) {
    for (int j = 0; j < d_model; ++j) {
      float acc = 0.f;
      for (int i = 0; i < d_model; ++i) {
        acc += attn[m * d_model + i] * wo[i * d_model + j];
      }
      y[m * d_model + j] = acc;
    }
  }
}

constexpr int TILE = 16;

// Row-major C[M, N] = A[M, K] * B[K, N]
__global__ void gemm_nn_tiled_kernel(const float* __restrict__ A,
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

// Scatter K_lin/V_lin [S, D] -> K_cache/V_cache [H, kv_max, Dh] and Q_lin [S, D] -> Q_h [H, S, Dh]
__global__ void layout_qkv_kernel(const float* __restrict__ Q_lin,
                                  const float* __restrict__ K_lin,
                                  const float* __restrict__ V_lin,
                                  float* __restrict__ Q_h,
                                  float* __restrict__ K_cache,
                                  float* __restrict__ V_cache, int S, int D,
                                  int H, int Dh, int kv_max,
                                  uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const size_t total = static_cast<size_t>(S) * D;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = tid; idx < total; idx += stride) {
    int m = static_cast<int>(idx / D);
    int j = static_cast<int>(idx - static_cast<size_t>(m) * D);
    int h = j / Dh;
    int d = j - h * Dh;
    size_t q_off = (static_cast<size_t>(h) * S + m) * Dh + d;
    size_t kv_off = (static_cast<size_t>(h) * kv_max + m) * Dh + d;
    Q_h[q_off] = Q_lin[idx];
    K_cache[kv_off] = K_lin[idx];
    V_cache[kv_off] = V_lin[idx];
  }
}

// Merge attn_h [H, S, Dh] -> attn [S, D]
__global__ void merge_heads_kernel(const float* __restrict__ attn_h,
                                   float* __restrict__ attn, int S, int D,
                                   int Dh, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const size_t total = static_cast<size_t>(S) * D;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = tid; idx < total; idx += stride) {
    int m = static_cast<int>(idx / D);
    int j = static_cast<int>(idx - static_cast<size_t>(m) * D);
    int h = j / Dh;
    int d = j - h * Dh;
    attn[idx] = attn_h[(static_cast<size_t>(h) * S + m) * Dh + d];
  }
}

// Pure FP32 CUDA Core causal FlashAttention-style kernel: 1 block per (h, m)
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__global__ void mha_causal_attn_fp32_kernel(const float* __restrict__ Q_h,
                                            const float* __restrict__ K_cache,
                                            const float* __restrict__ V_cache,
                                            float* __restrict__ attn, int S,
                                            int D, int H, int Dh, int kv_max,
                                            float score_scale,
                                            uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float smem[];
  float* s_q = smem;            // [Dh]
  float* s_scores = s_q + Dh;   // [S]
  __shared__ float s_buf[32];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int total_hm = H * S;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int hm = blockIdx.x; hm < total_hm; hm += gridDim.x) {
    const int h = hm / S;
    const int m = hm - h * S;
    const float* q_row = Q_h + (static_cast<size_t>(h) * S + m) * Dh;
    const float* k_head = K_cache + static_cast<size_t>(h) * kv_max * Dh;
    const float* v_head = V_cache + static_cast<size_t>(h) * kv_max * Dh;

    for (int d = tid; d < Dh; d += blockDim.x) s_q[d] = q_row[d];
    __syncthreads();

    // Compute QK^T for n = 0..m and local max
    float lmax = -FLT_MAX;
    for (int n = tid; n <= m; n += blockDim.x) {
      const float* kn = k_head + static_cast<size_t>(n) * Dh;
      float dot = 0.0f;
      for (int d = 0; d < Dh; ++d) dot += s_q[d] * kn[d];
      float sc = dot * score_scale;
      s_scores[n] = sc;
      lmax = fmaxf(lmax, sc);
    }
    float wm = warp_max(lmax);
    if (lane == 0) s_buf[wid] = wm;
    __syncthreads();
    if (wid == 0) {
      float bm = (lane < nwarps) ? s_buf[lane] : -FLT_MAX;
      bm = warp_max(bm);
      if (lane == 0) s_max = bm;
    }
    __syncthreads();

    const float mx = s_max;
    float lsum = 0.0f;
    for (int n = tid; n <= m; n += blockDim.x) {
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
      if (lane == 0) s_inv_sum = 1.0f / bs;
    }
    __syncthreads();

    const float inv_s = s_inv_sum;
    for (int n = tid; n <= m; n += blockDim.x) s_scores[n] *= inv_s;
    __syncthreads();

    // PV -> attn[m, h*Dh + d]
    float* out_row = attn + static_cast<size_t>(m) * D + h * Dh;
    for (int d = tid; d < Dh; d += blockDim.x) {
      float acc = 0.0f;
      for (int n = 0; n <= m; ++n) {
        acc += s_scores[n] * v_head[static_cast<size_t>(n) * Dh + d];
      }
      out_row[d] = acc;
    }
    __syncthreads();
  }
}

// In-place causal softmax on S_mat [H, S, S] (used by cublas_fp32 / cublas_fp16_tc)
__global__ void causal_softmax_kernel(float* __restrict__ S_mat,
                                      __half* __restrict__ P_half, int H, int S,
                                      float score_scale) {
  __shared__ float s_buf[32];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int total_hm = H * S;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int hm = blockIdx.x; hm < total_hm; hm += gridDim.x) {
    const int m = hm % S;
    float* row = S_mat + static_cast<size_t>(hm) * S;
    __half* hrow = P_half ? (P_half + static_cast<size_t>(hm) * S) : nullptr;

    float lmax = -FLT_MAX;
    for (int n = tid; n <= m; n += blockDim.x) {
      float v = row[n] * score_scale;
      row[n] = v;
      lmax = fmaxf(lmax, v);
    }
    float wm = warp_max(lmax);
    if (lane == 0) s_buf[wid] = wm;
    __syncthreads();
    if (wid == 0) {
      float bm = (lane < nwarps) ? s_buf[lane] : -FLT_MAX;
      bm = warp_max(bm);
      if (lane == 0) s_max = bm;
    }
    __syncthreads();

    const float mx = s_max;
    float lsum = 0.0f;
    for (int n = tid; n < S; n += blockDim.x) {
      float e = (n <= m) ? expf(row[n] - mx) : 0.0f;
      row[n] = e;
      lsum += e;
    }
    float ws = warp_sum(lsum);
    if (lane == 0) s_buf[wid] = ws;
    __syncthreads();
    if (wid == 0) {
      float bs = (lane < nwarps) ? s_buf[lane] : 0.0f;
      bs = warp_sum(bs);
      if (lane == 0) s_inv_sum = 1.0f / bs;
    }
    __syncthreads();

    const float inv_s = s_inv_sum;
    for (int n = tid; n < S; n += blockDim.x) {
      float p = row[n] * inv_s;
      row[n] = p;
      if (hrow) hrow[n] = __float2half(p);
    }
    __syncthreads();
  }
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (; idx < n; idx += stride) dst[idx] = __float2half(src[idx]);
}

__global__ void offline_weight_to_half(const float* __restrict__ src,
                                       __half* __restrict__ dst, size_t n) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (; idx < n; idx += stride) dst[idx] = __float2half(src[idx]);
}

constexpr int SMEM_S = 16;
constexpr int SMEM_D = 32;
constexpr int SMEM_H = 2;
constexpr int SMEM_DH = SMEM_D / SMEM_H;  // 16
constexpr int SMEM_SD = SMEM_S * SMEM_D;  // 512
constexpr int SMEM_DD = SMEM_D * SMEM_D;  // 1024
constexpr int SMEM_THREADS = 256;
constexpr int SMEM_REPS = 32;

__global__ void mha_prefill_fp32_smem_kernel(
    const float* __restrict__ x, const float* __restrict__ wq,
    const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ wo, float* __restrict__ y, float score_scale,
    int reps, uint64_t* __restrict__ d_cyc) {
  __shared__ float s_x[SMEM_SD];
  __shared__ float s_wq[SMEM_DD];
  __shared__ float s_wk[SMEM_DD];
  __shared__ float s_wv[SMEM_DD];
  __shared__ float s_wo[SMEM_DD];
  __shared__ float s_q[SMEM_SD];
  __shared__ float s_k[SMEM_SD];
  __shared__ float s_v[SMEM_SD];
  __shared__ float s_attn[SMEM_SD];
  __shared__ float s_y[SMEM_SD];
  __shared__ float s_sc[SMEM_H * SMEM_S * (SMEM_S + 1)];

  const int tid = threadIdx.x;
  for (int i = tid; i < SMEM_SD; i += SMEM_THREADS) s_x[i] = x[i];
  for (int i = tid; i < SMEM_DD; i += SMEM_THREADS) {
    s_wq[i] = wq[i];
    s_wk[i] = wk[i];
    s_wv[i] = wv[i];
    s_wo[i] = wo[i];
  }
  __syncthreads();

  const volatile float* vs_x = s_x;
  volatile float* vs_y = s_y;

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps = static_cast<float>(reps - 1 - rep) * 1e-4f;
    // 1. Q, K, V projections: [S, D] = [S, D] * [D, D]
    for (int idx = tid; idx < SMEM_SD; idx += SMEM_THREADS) {
      const int m = idx >> 5;
      const int j = idx & 31;
      float aq = 0.0f, ak = 0.0f, av = 0.0f;
      for (int i = 0; i < SMEM_D; ++i) {
        const float xi = vs_x[m * SMEM_D + i] + eps;
        const int woff = i * SMEM_D + j;
        aq = fmaf(xi, s_wq[woff], aq);
        ak = fmaf(xi, s_wk[woff], ak);
        av = fmaf(xi, s_wv[woff], av);
      }
      s_q[idx] = aq;
      s_k[idx] = ak;
      s_v[idx] = av;
    }
    __syncthreads();

    // 2. Causal QK^T scores: [H, S, S]
    for (int idx = tid; idx < SMEM_H * SMEM_S * SMEM_S; idx += SMEM_THREADS) {
      const int h = idx >> 8;
      const int rem = idx & 255;
      const int m = rem >> 4;
      const int n = rem & 15;
      if (n <= m) {
        float dot = 0.0f;
        const int qbase = m * SMEM_D + h * SMEM_DH;
        const int kbase = n * SMEM_D + h * SMEM_DH;
        for (int d = 0; d < SMEM_DH; ++d) {
          dot = fmaf(s_q[qbase + d], s_k[kbase + d], dot);
        }
        s_sc[(h * SMEM_S + m) * (SMEM_S + 1) + n] = dot * score_scale;
      }
    }
    __syncthreads();

    // 3. Causal row softmax (32 rows -> 32 threads)
    if (tid < SMEM_H * SMEM_S) {
      const int m = tid & 15;
      float* row = &s_sc[tid * (SMEM_S + 1)];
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

    // 4. PV: attn[m, j]
    for (int idx = tid; idx < SMEM_SD; idx += SMEM_THREADS) {
      const int m = idx >> 5;
      const int j = idx & 31;
      const int h = j >> 4;
      const float* row = &s_sc[(h * SMEM_S + m) * (SMEM_S + 1)];
      float acc = 0.0f;
      for (int n = 0; n <= m; ++n) {
        acc = fmaf(row[n], s_v[n * SMEM_D + j], acc);
      }
      s_attn[idx] = acc;
    }
    __syncthreads();

    // 5. Wo projection: y[m, j]
    for (int idx = tid; idx < SMEM_SD; idx += SMEM_THREADS) {
      const int m = idx >> 5;
      const int j = idx & 31;
      float acc = 0.0f;
      for (int i = 0; i < SMEM_D; ++i) {
        acc = fmaf(s_attn[m * SMEM_D + i], s_wo[i * SMEM_D + j], acc);
      }
      vs_y[idx] = acc;
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_SD; i += SMEM_THREADS) y[i] = s_y[i];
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
    std::fprintf(stderr, "Unsupported --impl %s for ah27_mha_prefill\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int S = SMEM_S, D = SMEM_D, H = SMEM_H, kv_max = SMEM_S;
    const int Dh = SMEM_DH;
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const size_t sd_elems = SMEM_SD;
    const size_t w_elems = SMEM_DD;
    const uint64_t total_products =
        (4ULL * static_cast<uint64_t>(S) * D * D +
         static_cast<uint64_t>(S) * (S + 1) * D) *
        static_cast<uint64_t>(SMEM_REPS);

    std::vector<float> h_x(sd_elems), h_wq(w_elems), h_wk(w_elems),
        h_wv(w_elems), h_wo(w_elems), h_y(sd_elems, 0.0f);
    for (size_t i = 0; i < sd_elems; ++i) {
      h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }
    for (size_t i = 0; i < w_elems; ++i) {
      h_wq[i] = static_cast<float>(static_cast<int>((i * 3 + 1) % 11) - 5) * 0.125f;
      h_wk[i] = static_cast<float>(static_cast<int>((i * 5 + 2) % 11) - 5) * 0.125f;
      h_wv[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 11) - 5) * 0.125f;
      h_wo[i] = static_cast<float>(static_cast<int>((i * 9 + 4) % 11) - 5) * 0.125f;
    }

    float *d_x = nullptr, *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr,
          *d_wo = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sd_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wq, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wk, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wv, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wo, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, sd_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sd_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wv, h_wv.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wo, h_wo.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      mha_prefill_fp32_smem_kernel<<<1, SMEM_THREADS>>>(
          d_x, d_wq, d_wk, d_wv, d_wo, d_y, score_scale, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, sd_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = sd_elems;
    if (cli.verify) {
      const double tol_abs = 1e-3;
      const double tol_rel = 1e-3;
      std::vector<float> ref_kc(sd_elems, 0.0f), ref_vc(sd_elems, 0.0f),
          ref_y(sd_elems, 0.0f);
      ref_mha_prefill_fp32(h_x.data(), h_wq.data(), h_wk.data(), h_wv.data(),
                           h_wo.data(), ref_kc.data(), ref_vc.data(),
                           ref_y.data(), S, D, H, kv_max, score_scale);
      vs.mode = "full";
      vs.checked_elements = sd_elems;
      for (size_t i = 0; i < sd_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(ref_y[i]));
        double denom = std::fabs(static_cast<double>(ref_y[i]));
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

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_wq));
    CUDA_CHECK(cudaFree(d_wk));
    CUDA_CHECK(cudaFree(d_wv));
    CUDA_CHECK(cudaFree(d_wo));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah27_mha_prefill";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "S=" + std::to_string(S) + ",D=" + std::to_string(D) +
                     ",H=" + std::to_string(H) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "product";
    rec.denom_count = total_products;
    rec.flops = 2.0 * static_cast<double>(total_products);
    rec.bytes_moved = (4.0 * static_cast<double>(w_elems) +
                       4.0 * static_cast<double>(sd_elems)) *
                      sizeof(float) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident full FP32 MHA causal prefill (30.2 KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int S = 8, D = 32, H = 2, kv_max = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    S = 8;
    D = 32;
    H = 2;
    kv_max = 32;
  } else if (cli.tier == "sm1") {
    S = 64;
    D = 256;
    H = 4;
    kv_max = 64;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    S = 512;
    D = 2048;
    H = 16;
    kv_max = 512;
  } else if (cli.tier == "custom") {
    S = 128;
    D = 256;
    H = 4;
    kv_max = 128;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (s_ov > 0) S = s_ov;
  if (d_ov > 0) D = d_ov;
  if (h_ov > 0) H = h_ov;
  if (kv_max < S) kv_max = S;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int Dh = D / H;
  const float score_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  const size_t sd_elems = static_cast<size_t>(S) * D;
  const size_t w_elems = static_cast<size_t>(D) * D;
  const size_t kv_elems = static_cast<size_t>(H) * kv_max * Dh;
  const uint64_t total_products =
      4ULL * static_cast<uint64_t>(S) * D * D +
      static_cast<uint64_t>(S) * (S + 1) * D;

  const float w_scale = (D >= 256) ? (0.25f / std::sqrt(static_cast<float>(D)))
                                   : 0.125f;
  std::vector<float> h_x(sd_elems), h_wq(w_elems), h_wk(w_elems), h_wv(w_elems),
      h_wo(w_elems), h_y(sd_elems, 0.0f);
  for (size_t i = 0; i < sd_elems; ++i) {
    h_x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (size_t i = 0; i < w_elems; ++i) {
    h_wq[i] = static_cast<float>(static_cast<int>((i * 3 + 1) % 11) - 5) * w_scale;
    h_wk[i] = static_cast<float>(static_cast<int>((i * 5 + 2) % 11) - 5) * w_scale;
    h_wv[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 11) - 5) * w_scale;
    h_wo[i] = static_cast<float>(static_cast<int>((i * 9 + 4) % 11) - 5) * w_scale;
  }

  float *d_x = nullptr, *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr,
        *d_wo = nullptr, *d_y = nullptr;
  float *d_qlin = nullptr, *d_klin = nullptr, *d_vlin = nullptr;
  float *d_qh = nullptr, *d_kcache = nullptr, *d_vcache = nullptr;
  float *d_attn = nullptr, *d_attnh = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_wq, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_wk, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_wv, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_wo, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_qlin, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_klin, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_vlin, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_qh, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_kcache, kv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_vcache, kv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_attn, sd_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_attnh, sd_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sd_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wv, h_wv.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wo, h_wo.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
  });

  int active_sms = -1;
  std::string grid_str = "lib";
  std::string block_str = "lib";
  TimingStats timing;
  std::string notes;
  std::string precision = "fp32";
  bool uses_tc = false;

  if (cli.impl == "cuda_core") {
    const int tx = (D + TILE - 1) / TILE;
    const int ty = (S + TILE - 1) / TILE;
    int gblocks = tx * ty;
    if (gblocks > dev.total_sms * 32) gblocks = dev.total_sms * 32;
    if (grid_cap > 0 && gblocks > grid_cap) gblocks = grid_cap;
    if (gblocks < 1) gblocks = 1;
    dim3 bdim(TILE, TILE);

    int lblocks = static_cast<int>((sd_elems + 255) / 256);
    if (lblocks > dev.total_sms * 32) lblocks = dev.total_sms * 32;
    if (grid_cap > 0 && lblocks > grid_cap) lblocks = grid_cap;
    if (lblocks < 1) lblocks = 1;

    int ablocks = H * S;
    if (ablocks > dev.total_sms * 32) ablocks = dev.total_sms * 32;
    if (grid_cap > 0 && ablocks > grid_cap) ablocks = grid_cap;
    if (ablocks < 1) ablocks = 1;
    int athreads = (S <= 32) ? 32 : ((S <= 128) ? 128 : 256);
    size_t smem_bytes = static_cast<size_t>(Dh + S) * sizeof(float);

    grid_str = std::to_string(gblocks);
    block_str = "16x16";

    auto launch = [&](uint32_t* sm_hits) {
      gemm_nn_tiled_kernel<<<gblocks, bdim>>>(d_x, d_wq, d_qlin, S, D, D, sm_hits);
      gemm_nn_tiled_kernel<<<gblocks, bdim>>>(d_x, d_wk, d_klin, S, D, D, sm_hits);
      gemm_nn_tiled_kernel<<<gblocks, bdim>>>(d_x, d_wv, d_vlin, S, D, D, sm_hits);
      layout_qkv_kernel<<<lblocks, 256>>>(d_qlin, d_klin, d_vlin, d_qh, d_kcache,
                                          d_vcache, S, D, H, Dh, kv_max, sm_hits);
      mha_causal_attn_fp32_kernel<<<ablocks, athreads, smem_bytes>>>(
          d_qh, d_kcache, d_vcache, d_attn, S, D, H, Dh, kv_max, score_scale,
          sm_hits);
      gemm_nn_tiled_kernel<<<gblocks, bdim>>>(d_attn, d_wo, d_y, S, D, D, sm_hits);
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
    notes = "full FP32 MHA causal prefill: tiled GEMM + causal attn (CUDA Core)";
  } else if (cli.impl == "cublas_fp32") {
    float* d_Smat = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Smat, static_cast<size_t>(H) * S * S * sizeof(float)));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

    int lblocks = static_cast<int>((sd_elems + 255) / 256);
    if (lblocks > dev.total_sms * 32) lblocks = dev.total_sms * 32;
    if (lblocks < 1) lblocks = 1;
    int sblocks = H * S;
    if (sblocks > dev.total_sms * 32) sblocks = dev.total_sms * 32;
    int sthreads = (S <= 32) ? 32 : ((S <= 128) ? 128 : 256);

    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D, &alpha,
                               d_wq, D, d_x, D, &beta, d_qlin, D));
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D, &alpha,
                               d_wk, D, d_x, D, &beta, d_klin, D));
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D, &alpha,
                               d_wv, D, d_x, D, &beta, d_vlin, D));
      layout_qkv_kernel<<<lblocks, 256>>>(d_qlin, d_klin, d_vlin, d_qh, d_kcache,
                                          d_vcache, S, D, H, Dh, kv_max, nullptr);
      // QK^T: row-major [S, Dh] * [S, Dh]^T = [S, S]
      // col-major: S^T[S, S] = K[Dh, S]^T * Q^T[Dh, S] -> opT(K^T) * opN(Q^T)
      CUBLAS_CHECK(cublasSgemmStridedBatched(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, S, S, Dh, &alpha, d_kcache, Dh,
          static_cast<long long>(kv_max) * Dh, d_qh, Dh,
          static_cast<long long>(S) * Dh, &beta, d_Smat, S,
          static_cast<long long>(S) * S, H));
      causal_softmax_kernel<<<sblocks, sthreads>>>(d_Smat, nullptr, H, S,
                                                   score_scale);
      // PV: row-major [S, S] * [S, Dh] = [S, Dh]
      // col-major: A^T[Dh, S] = V^T[Dh, S] * P^T[S, S]
      CUBLAS_CHECK(cublasSgemmStridedBatched(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, S, S, &alpha, d_vcache, Dh,
          static_cast<long long>(kv_max) * Dh, d_Smat, S,
          static_cast<long long>(S) * S, &beta, d_attnh, Dh,
          static_cast<long long>(S) * Dh, H));
      merge_heads_kernel<<<lblocks, 256>>>(d_attnh, d_attn, S, D, Dh, nullptr);
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D, &alpha,
                               d_wo, D, d_attn, D, &beta, d_y, D));
      CUDA_CHECK(cudaGetLastError());
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_Smat));
    notes = "full FP32 MHA prefill: cuBLAS SGEMM/Batched (TC disabled) + causal softmax";
  } else {
    precision = "fp16_in_fp32_acc";
    uses_tc = true;
    float* d_Smat = nullptr;
    __half *d_xh = nullptr, *d_wqh = nullptr, *d_wkh = nullptr, *d_wvh = nullptr,
           *d_woh = nullptr, *d_qhh = nullptr, *d_kch = nullptr,
           *d_vch = nullptr, *d_Ph = nullptr, *d_attnh_in = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Smat, static_cast<size_t>(H) * S * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xh, sd_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wqh, w_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wkh, w_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wvh, w_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_woh, w_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_qhh, sd_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kch, kv_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_vch, kv_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Ph, static_cast<size_t>(H) * S * S * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_attnh_in, sd_elems * sizeof(__half)));
    {
      int b = dev.total_sms * 8;
      offline_weight_to_half<<<b, 256>>>(d_wq, d_wqh, w_elems);
      offline_weight_to_half<<<b, 256>>>(d_wk, d_wkh, w_elems);
      offline_weight_to_half<<<b, 256>>>(d_wv, d_wvh, w_elems);
      offline_weight_to_half<<<b, 256>>>(d_wo, d_woh, w_elems);
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    int lblocks = static_cast<int>((sd_elems + 255) / 256);
    if (lblocks > dev.total_sms * 32) lblocks = dev.total_sms * 32;
    if (lblocks < 1) lblocks = 1;
    int sblocks = H * S;
    if (sblocks > dev.total_sms * 32) sblocks = dev.total_sms * 32;
    int sthreads = (S <= 32) ? 32 : ((S <= 128) ? 128 : 256);

    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
      fp32_to_fp16_kernel<<<lblocks, 256>>>(d_x, d_xh, sd_elems);
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D,
                                &alpha, d_wqh, CUDA_R_16F, D, d_xh, CUDA_R_16F,
                                D, &beta, d_qlin, CUDA_R_32F, D,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D,
                                &alpha, d_wkh, CUDA_R_16F, D, d_xh, CUDA_R_16F,
                                D, &beta, d_klin, CUDA_R_32F, D,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D,
                                &alpha, d_wvh, CUDA_R_16F, D, d_xh, CUDA_R_16F,
                                D, &beta, d_vlin, CUDA_R_32F, D,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      layout_qkv_kernel<<<lblocks, 256>>>(d_qlin, d_klin, d_vlin, d_qh, d_kcache,
                                          d_vcache, S, D, H, Dh, kv_max, nullptr);
      fp32_to_fp16_kernel<<<lblocks, 256>>>(d_qh, d_qhh, sd_elems);
      fp32_to_fp16_kernel<<<lblocks, 256>>>(d_kcache, d_kch, kv_elems);
      fp32_to_fp16_kernel<<<lblocks, 256>>>(d_vcache, d_vch, kv_elems);
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, S, S, Dh, &alpha, d_kch, CUDA_R_16F,
          Dh, static_cast<long long>(kv_max) * Dh, d_qhh, CUDA_R_16F, Dh,
          static_cast<long long>(S) * Dh, &beta, d_Smat, CUDA_R_32F, S,
          static_cast<long long>(S) * S, H, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      causal_softmax_kernel<<<sblocks, sthreads>>>(d_Smat, d_Ph, H, S,
                                                   score_scale);
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, S, S, &alpha, d_vch, CUDA_R_16F,
          Dh, static_cast<long long>(kv_max) * Dh, d_Ph, CUDA_R_16F, S,
          static_cast<long long>(S) * S, &beta, d_attnh, CUDA_R_32F, Dh,
          static_cast<long long>(S) * Dh, H, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      merge_heads_kernel<<<lblocks, 256>>>(d_attnh, d_attn, S, D, Dh, nullptr);
      fp32_to_fp16_kernel<<<lblocks, 256>>>(d_attn, d_attnh_in, sd_elems);
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, S, D,
                                &alpha, d_woh, CUDA_R_16F, D, d_attnh_in,
                                CUDA_R_16F, D, &beta, d_y, CUDA_R_32F, D,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CUDA_CHECK(cudaGetLastError());
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_Smat));
    CUDA_CHECK(cudaFree(d_xh));
    CUDA_CHECK(cudaFree(d_wqh));
    CUDA_CHECK(cudaFree(d_wkh));
    CUDA_CHECK(cudaFree(d_wvh));
    CUDA_CHECK(cudaFree(d_woh));
    CUDA_CHECK(cudaFree(d_qhh));
    CUDA_CHECK(cudaFree(d_kch));
    CUDA_CHECK(cudaFree(d_vch));
    CUDA_CHECK(cudaFree(d_Ph));
    CUDA_CHECK(cudaFree(d_attnh_in));
    notes = "full MHA prefill: cuBLAS FP16->FP32 Tensor Core GEMMs + FP32 causal softmax";
  }

  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, sd_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = sd_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 1e-3;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 1e-3;
    const int s_chk = (total_products <= 30000000ULL) ? S : ((S < 16) ? S : 16);
    const size_t chk_elems = static_cast<size_t>(s_chk) * D;
    const size_t chk_kv = static_cast<size_t>(H) * s_chk * Dh;
    std::vector<float> ref_kc(chk_kv, 0.0f), ref_vc(chk_kv, 0.0f),
        ref_y(chk_elems, 0.0f);
    ref_mha_prefill_fp32(h_x.data(), h_wq.data(), h_wk.data(), h_wv.data(),
                         h_wo.data(), ref_kc.data(), ref_vc.data(),
                         ref_y.data(), s_chk, D, H, s_chk, score_scale);
    vs.mode = (s_chk == S) ? "full" : "causal_prefix_16tok";
    vs.checked_elements = chk_elems;
    for (size_t i = 0; i < chk_elems; ++i) {
      double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(ref_y[i]));
      double denom = std::fabs(static_cast<double>(ref_y[i]));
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

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_wq));
  CUDA_CHECK(cudaFree(d_wk));
  CUDA_CHECK(cudaFree(d_wv));
  CUDA_CHECK(cudaFree(d_wo));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_qlin));
  CUDA_CHECK(cudaFree(d_klin));
  CUDA_CHECK(cudaFree(d_vlin));
  CUDA_CHECK(cudaFree(d_qh));
  CUDA_CHECK(cudaFree(d_kcache));
  CUDA_CHECK(cudaFree(d_vcache));
  CUDA_CHECK(cudaFree(d_attn));
  CUDA_CHECK(cudaFree(d_attnh));

  BenchRecord rec;
  rec.case_id = "ah27_mha_prefill";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = precision;
  rec.uses_tensor_core_expected = uses_tc;
  rec.shape_desc = "S=" + std::to_string(S) + ",D=" + std::to_string(D) +
                   ",H=" + std::to_string(H);
  rec.denom_type = "product";
  rec.denom_count = total_products;
  rec.flops = 2.0 * static_cast<double>(total_products);
  rec.bytes_moved = (4.0 * static_cast<double>(w_elems) +
                     4.0 * static_cast<double>(sd_elems)) *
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
