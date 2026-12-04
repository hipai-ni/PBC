// ============================================================================
// File: GPGPU_Nvidia/src/aihot_fp32/ah33_mha_decode.cu
// Description:
//     CUDA/HIP benchmark for AH33 Multi-Head Attention Decode (FP32 / FP16 TC):
//       Q/K/V proj + KV-cache append -> QK + softmax + PV -> Wo proj.
//     Tiers:
//       - upu  : B=1,  D=32,   H=2,  KV_max=8,   kv_len=7  (matches UPU single-req)
//       - sm1  : B=1,  D=128,  H=4,  KV_max=64,  kv_len=63
//       - full : B=64, D=2048, H=16, KV_max=512, kv_len=511 (matches ah34_mla_decode)
//     Tracks:
//       - cuda_core      : FP32 GEMM/GEMV + FP32 KV-cache attention (TC=0)
//       - cublas_fp32    : cuBLAS/hipBLAS FP32 (TC=0) + FP32 KV-cache attention
//       - cublas_fp16_tc : cuBLAS/hipBLAS FP16->FP32 TC/WMMA projections +
//                          FP16 KV-cache read / FP32 accumulate attention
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

// Exact FP32 CPU reference for Batch MHA Decode (B=1 matches ah33_mha_decode.c verbatim)
void ref_mha_decode_batch_fp32(const float* x, const float* wq, const float* wk,
                               const float* wv, const float* wo, float* k_cache,
                               float* v_cache, float* y, int B, int D, int H,
                               int kv_max, int kv_len, float score_scale) {
  const int Dh = D / H;
  const int valid_kv = kv_len + 1;
  std::vector<float> q(D), attn(D), scores(valid_kv);

  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * D;
    float* yb = y + static_cast<size_t>(b) * D;
    float* kb_base = k_cache + static_cast<size_t>(b) * H * kv_max * Dh;
    float* vb_base = v_cache + static_cast<size_t>(b) * H * kv_max * Dh;

    for (int j = 0; j < D; ++j) {
      float aq = 0.f, ak = 0.f, av = 0.f;
      for (int i = 0; i < D; ++i) {
        float xi = xb[i];
        size_t woff = static_cast<size_t>(i) * D + j;
        aq += xi * wq[woff];
        ak += xi * wk[woff];
        av += xi * wv[woff];
      }
      int h = j / Dh;
      int d = j - h * Dh;
      size_t ci = (static_cast<size_t>(h) * kv_max + kv_len) * Dh + d;
      q[j] = aq;
      kb_base[ci] = ak;
      vb_base[ci] = av;
    }

    for (int h = 0; h < H; ++h) {
      float max_s = -INFINITY, sum = 0.f;
      for (int n = 0; n < valid_kv; ++n) {
        float dot = 0.f;
        const float* kn = kb_base + (static_cast<size_t>(h) * kv_max + n) * Dh;
        for (int d = 0; d < Dh; ++d) dot += q[h * Dh + d] * kn[d];
        scores[n] = dot * score_scale;
        if (scores[n] > max_s) max_s = scores[n];
      }
      for (int n = 0; n < valid_kv; ++n) {
        scores[n] = expf(scores[n] - max_s);
        sum += scores[n];
      }
      for (int n = 0; n < valid_kv; ++n) scores[n] /= sum;
      for (int d = 0; d < Dh; ++d) {
        float acc = 0.f;
        for (int n = 0; n < valid_kv; ++n) {
          acc += scores[n] * vb_base[(static_cast<size_t>(h) * kv_max + n) * Dh + d];
        }
        attn[h * Dh + d] = acc;
      }
    }

    for (int j = 0; j < D; ++j) {
      float acc = 0.f;
      for (int i = 0; i < D; ++i) acc += attn[i] * wo[static_cast<size_t>(i) * D + j];
      yb[j] = acc;
    }
  }
}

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

// Tiled FP32 GEMM C[M, N] = A[M, K] * B[K, N]
constexpr int BM = 16, BN = 16, BK = 16;
__global__ void gemm_fp32_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C, int M, int N, int K,
                                 uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BK][BN + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * BM + ty;
  const int col = blockIdx.x * BN + tx;
  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    sA[ty][tx] = (row < M && (k0 + tx) < K) ? A[static_cast<size_t>(row) * K + k0 + tx] : 0.0f;
    sB[ty][tx] = ((k0 + ty) < K && col < N) ? B[static_cast<size_t>(k0 + ty) * N + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) acc = fmaf(sA[ty][k], sB[k][tx], acc);
    __syncthreads();
  }
  if (row < M && col < N) C[static_cast<size_t>(row) * N + col] = acc;
}

// Append newly projected K_new[B, D] and V_new[B, D] into [B, H, kv_max, Dh] caches
__global__ void append_kv_cache_kernel(const float* __restrict__ k_new,
                                       const float* __restrict__ v_new,
                                       float* __restrict__ k_cache,
                                       float* __restrict__ v_cache,
                                       __half* __restrict__ k_cache16,
                                       __half* __restrict__ v_cache16, int B,
                                       int H, int Dh, int kv_max, int kv_len) {
  const int D = H * Dh;
  const int total = B * D;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += blockDim.x * gridDim.x) {
    int b = idx / D;
    int j = idx - b * D;
    int h = j / Dh;
    int d = j - h * Dh;
    size_t dst = ((static_cast<size_t>(b) * H + h) * kv_max + kv_len) * Dh + d;
    float kv = k_new[idx];
    float vv = v_new[idx];
    if (k_cache) k_cache[dst] = kv;
    if (v_cache) v_cache[dst] = vv;
    if (k_cache16) k_cache16[dst] = __float2half(kv);
    if (v_cache16) v_cache16[dst] = __float2half(vv);
  }
}

// Batched MHA KV-cache attention: 1 block per (b, h)
template <bool USE_FP16_KV>
__global__ void mha_decode_attn_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ k_cache32,
                                       const float* __restrict__ v_cache32,
                                       const __half* __restrict__ k_cache16,
                                       const __half* __restrict__ v_cache16,
                                       float* __restrict__ attn_out,
                                       __half* __restrict__ attn_out16, int B,
                                       int H, int Dh, int kv_max, int valid_kv,
                                       float scale, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float smem[];
  float* s_q = smem;
  float* s_scores = s_q + Dh;
  __shared__ float s_buf[32];
  __shared__ float s_scalar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const int total_bh = B * H;

  for (int bh = blockIdx.x; bh < total_bh; bh += gridDim.x) {
    const float* q = Q + static_cast<size_t>(bh) * Dh;
    const size_t kv_base = static_cast<size_t>(bh) * kv_max * Dh;
    float* out = attn_out + static_cast<size_t>(bh) * Dh;
    __half* out16 = attn_out16 ? (attn_out16 + static_cast<size_t>(bh) * Dh) : nullptr;

    for (int d = tid; d < Dh; d += blockDim.x) s_q[d] = q[d];
    __syncthreads();

    float lmax = -FLT_MAX;
    for (int n = wid; n < valid_kv; n += nwarps) {
      float dot = 0.0f;
      size_t off = kv_base + static_cast<size_t>(n) * Dh;
      if (USE_FP16_KV) {
        const __half* kn = k_cache16 + off;
        for (int d = lane; d < Dh; d += 32) dot = fmaf(s_q[d], __half2float(kn[d]), dot);
      } else {
        const float* kn = k_cache32 + off;
        for (int d = lane; d < Dh; d += 32) dot = fmaf(s_q[d], kn[d], dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) {
        float sc = dot * scale;
        s_scores[n] = sc;
        lmax = fmaxf(lmax, sc);
      }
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

    for (int d = tid; d < Dh; d += blockDim.x) {
      float acc = 0.0f;
      if (USE_FP16_KV) {
        for (int n = 0; n < valid_kv; ++n)
          acc = fmaf(s_scores[n], __half2float(v_cache16[kv_base + static_cast<size_t>(n) * Dh + d]), acc);
      } else {
        for (int n = 0; n < valid_kv; ++n)
          acc = fmaf(s_scores[n], v_cache32[kv_base + static_cast<size_t>(n) * Dh + d], acc);
      }
      out[d] = acc;
      if (out16) out16[d] = __float2half(acc);
    }
    __syncthreads();
  }
}

__global__ void row_softmax_scale_kernel(float* __restrict__ S_mat,
                                         __half* __restrict__ P16, int rows,
                                         int valid_kv, float scale) {
  __shared__ float s_buf[32];
  __shared__ float s_scalar;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    float* row = S_mat + static_cast<size_t>(r) * valid_kv;
    __half* row16 = P16 ? (P16 + static_cast<size_t>(r) * valid_kv) : nullptr;
    float lmax = -FLT_MAX;
    for (int t = tid; t < valid_kv; t += blockDim.x) {
      float v = row[t] * scale;
      row[t] = v;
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
    for (int t = tid; t < valid_kv; t += blockDim.x) {
      float e = expf(row[t] - mx);
      row[t] = e;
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
    for (int t = tid; t < valid_kv; t += blockDim.x) {
      float p = row[t] * inv;
      row[t] = p;
      if (row16) row16[t] = __float2half(p);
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
    std::fprintf(stderr, "Unsupported --impl %s for ah33_mha_decode\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int B = 1, D = 32, H = 2, kv_max = 8, kv_len = 7;
  if (cli.tier == "upu") {
    B = 1; D = 32; H = 2; kv_max = 8; kv_len = 7;
  } else if (cli.tier == "sm1" || cli.tier == "smem") {
    B = 1; D = 128; H = 4; kv_max = 64; kv_len = 63;
  } else {
    // full tier: B=64 Batch Decode matching ah34_mla_decode (B=64, KV=512, D=2048, H=16)
    B = 64; D = 2048; H = 16; kv_max = 512; kv_len = 511;
  }

  const int Dh = D / H;
  const int valid_kv = kv_len + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));

  const size_t x_elems = static_cast<size_t>(B) * D;
  const size_t w_elems = static_cast<size_t>(D) * D;
  const size_t kv_elems = static_cast<size_t>(B) * H * kv_max * Dh;

  std::vector<float> h_x(x_elems), h_wq(w_elems), h_wk(w_elems), h_wv(w_elems), h_wo(w_elems);
  std::vector<float> h_kc(kv_elems), h_vc(kv_elems), h_y(x_elems, 0.0f);

  auto fill_det = [](std::vector<float>& v, uint32_t seed, float amp) {
    uint32_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = (static_cast<float>((s >> 16) & 0xFFFF) / 32768.0f - 1.0f) * amp;
    }
  };
  const float wamp = 0.25f / std::sqrt(static_cast<float>(D));
  fill_det(h_x, 11u, 0.5f);
  fill_det(h_wq, 23u, wamp);
  fill_det(h_wk, 37u, wamp);
  fill_det(h_wv, 53u, wamp);
  fill_det(h_wo, 71u, wamp);
  fill_det(h_kc, 97u, 0.25f);
  fill_det(h_vc, 113u, 0.25f);

  auto alloc_f = [](size_t n) -> float* {
    float* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
  };
  float *d_x = alloc_f(x_elems), *d_y = alloc_f(x_elems);
  float *d_wq = alloc_f(w_elems), *d_wk = alloc_f(w_elems), *d_wv = alloc_f(w_elems), *d_wo = alloc_f(w_elems);
  float *d_kc = alloc_f(kv_elems), *d_vc = alloc_f(kv_elems);
  float *d_q = alloc_f(x_elems), *d_kn = alloc_f(x_elems), *d_vn = alloc_f(x_elems), *d_attn = alloc_f(x_elems);

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wv, h_wv.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wo, h_wo.data(), w_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  });

  cublasHandle_t handle = nullptr;
  float* d_scores = nullptr;
  __half *d_wq16 = nullptr, *d_wk16 = nullptr, *d_wv16 = nullptr, *d_wo16 = nullptr;
  __half *d_kc16 = nullptr, *d_vc16 = nullptr, *d_x16 = nullptr, *d_attn16 = nullptr;
  __half *d_q16 = nullptr, *d_p16 = nullptr;
  const size_t s_elems = static_cast<size_t>(B) * H * valid_kv;

  if (cli.impl != "cuda_core") {
    d_scores = alloc_f(s_elems);
    CUBLAS_CHECK(cublasCreate(&handle));
    if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    } else {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      auto alloc_h = [](size_t n) -> __half* {
        __half* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(__half)));
        return p;
      };
      auto cast_off = [&](const float* src, __half* dst, size_t n) {
        offline_weight_to_half_kernel<<<dev.total_sms * 8, 256>>>(src, dst, n);
        CUDA_CHECK(cudaGetLastError());
      };
      d_wq16 = alloc_h(w_elems); cast_off(d_wq, d_wq16, w_elems);
      d_wk16 = alloc_h(w_elems); cast_off(d_wk, d_wk16, w_elems);
      d_wv16 = alloc_h(w_elems); cast_off(d_wv, d_wv16, w_elems);
      d_wo16 = alloc_h(w_elems); cast_off(d_wo, d_wo16, w_elems);
      d_kc16 = alloc_h(kv_elems); cast_off(d_kc, d_kc16, kv_elems);
      d_vc16 = alloc_h(kv_elems); cast_off(d_vc, d_vc16, kv_elems);
      d_x16 = alloc_h(x_elems);
      d_q16 = alloc_h(x_elems);
      d_p16 = alloc_h(s_elems);
      d_attn16 = alloc_h(x_elems);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  const float alpha = 1.0f, beta0 = 0.0f;
  const size_t attn_smem = static_cast<size_t>(Dh + valid_kv) * sizeof(float);

  auto run_proj = [&](const float* A, const __half* A16, const float* W,
                      const __half* W16, float* C, uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      dim3 grid((D + BN - 1) / BN, (B + BM - 1) / BM);
      dim3 blk(BN, BM);
      gemm_fp32_kernel<<<grid, blk>>>(A, W, C, B, D, D, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, B, D,
                                &alpha, W, CUDA_R_32F, D, A, CUDA_R_32F, D,
                                &beta0, C, CUDA_R_32F, D,
                                CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    } else {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, B, D,
                                &alpha, W16, CUDA_R_16F, D, A16, CUDA_R_16F, D,
                                &beta0, C, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };

  auto run_forward = [&](uint32_t* sm_hits) {
    if (cli.impl == "cublas_fp16_tc") {
      int b_cast = std::min(static_cast<int>((x_elems + 255) / 256), dev.total_sms * 32);
      fp32_to_fp16_kernel<<<b_cast, 256>>>(d_x, d_x16, x_elems);
      CUDA_CHECK(cudaGetLastError());
    }
    run_proj(d_x, d_x16, d_wq, d_wq16, d_q, sm_hits);
    run_proj(d_x, d_x16, d_wk, d_wk16, d_kn, sm_hits);
    run_proj(d_x, d_x16, d_wv, d_wv16, d_vn, sm_hits);

    int b_app = std::min(static_cast<int>((x_elems + 255) / 256), dev.total_sms * 32);
    append_kv_cache_kernel<<<b_app, 256>>>(
        d_kn, d_vn, (cli.impl == "cublas_fp16_tc") ? nullptr : d_kc,
        (cli.impl == "cublas_fp16_tc") ? nullptr : d_vc, d_kc16, d_vc16, B, H,
        Dh, kv_max, kv_len);
    CUDA_CHECK(cudaGetLastError());

    int b_attn = std::min(B * H, dev.total_sms * 32);
    int t_attn = (valid_kv <= 64) ? 64 : 256;
    if (cli.impl == "cuda_core") {
      mha_decode_attn_kernel<false><<<b_attn, t_attn, attn_smem>>>(
          d_q, d_kc, d_vc, nullptr, nullptr, d_attn, nullptr, B, H, Dh, kv_max,
          valid_kv, scale, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, 1, Dh, &alpha, d_kc,
          CUDA_R_32F, Dh, static_cast<long long>(kv_max) * Dh, d_q, CUDA_R_32F,
          Dh, Dh, &beta0, d_scores, CUDA_R_32F, valid_kv, valid_kv, B * H,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      row_softmax_scale_kernel<<<b_attn, t_attn>>>(d_scores, nullptr, B * H,
                                                   valid_kv, scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, 1, valid_kv, &alpha, d_vc,
          CUDA_R_32F, Dh, static_cast<long long>(kv_max) * Dh, d_scores,
          CUDA_R_32F, valid_kv, valid_kv, &beta0, d_attn, CUDA_R_32F, Dh, Dh,
          B * H, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    } else {
      int b_cast = std::min(static_cast<int>((x_elems + 255) / 256), dev.total_sms * 32);
      fp32_to_fp16_kernel<<<b_cast, 256>>>(d_q, d_q16, x_elems);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, 1, Dh, &alpha, d_kc16,
          CUDA_R_16F, Dh, static_cast<long long>(kv_max) * Dh, d_q16,
          CUDA_R_16F, Dh, Dh, &beta0, d_scores, CUDA_R_32F, valid_kv, valid_kv,
          B * H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      row_softmax_scale_kernel<<<b_attn, t_attn>>>(d_scores, d_p16, B * H,
                                                   valid_kv, scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, 1, valid_kv, &alpha, d_vc16,
          CUDA_R_16F, Dh, static_cast<long long>(kv_max) * Dh, d_p16,
          CUDA_R_16F, valid_kv, valid_kv, &beta0, d_attn, CUDA_R_32F, Dh, Dh,
          B * H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      fp32_to_fp16_kernel<<<b_cast, 256>>>(d_attn, d_attn16, x_elems);
      CUDA_CHECK(cudaGetLastError());
    }

    run_proj(d_attn, d_attn16, d_wo, d_wo16, d_y, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, x_elems * sizeof(float), cudaMemcpyDeviceToHost));
  });

  const uint64_t work_products =
      4ULL * static_cast<uint64_t>(B) * static_cast<uint64_t>(D) * static_cast<uint64_t>(D) +
      2ULL * static_cast<uint64_t>(B) * static_cast<uint64_t>(H) *
          static_cast<uint64_t>(valid_kv) * static_cast<uint64_t>(Dh);

  VerifyStats vs;
  vs.total_elements = x_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 1e-2 : 2e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 1e-2 : 2e-4;
    const int b_chk = (work_products <= 30000000ULL) ? B : std::min(B, 4);
    std::vector<float> ref_kc(h_kc.begin(), h_kc.begin() + static_cast<size_t>(b_chk) * H * kv_max * Dh);
    std::vector<float> ref_vc(h_vc.begin(), h_vc.begin() + static_cast<size_t>(b_chk) * H * kv_max * Dh);
    std::vector<float> ref_y(static_cast<size_t>(b_chk) * D, 0.0f);
    ref_mha_decode_batch_fp32(h_x.data(), h_wq.data(), h_wk.data(), h_wv.data(),
                              h_wo.data(), ref_kc.data(), ref_vc.data(),
                              ref_y.data(), b_chk, D, H, kv_max, kv_len, scale);
    vs.mode = (b_chk == B) ? "full" : "batch_prefix_4";
    vs.checked_elements = static_cast<size_t>(b_chk) * D;
    for (size_t i = 0; i < vs.checked_elements; ++i) {
      double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(ref_y[i]));
      double denom = std::fabs(static_cast<double>(ref_y[i]));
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
  cudaFree(d_x); cudaFree(d_y); cudaFree(d_wq); cudaFree(d_wk); cudaFree(d_wv); cudaFree(d_wo);
  cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_q); cudaFree(d_kn); cudaFree(d_vn); cudaFree(d_attn);
  if (d_scores) cudaFree(d_scores);
  if (d_wq16) {
    cudaFree(d_wq16); cudaFree(d_wk16); cudaFree(d_wv16); cudaFree(d_wo16);
    cudaFree(d_kc16); cudaFree(d_vc16); cudaFree(d_x16); cudaFree(d_attn16);
    cudaFree(d_q16); cudaFree(d_p16);
  }

  BenchRecord rec;
  rec.case_id = "ah33_mha_decode";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = (cli.impl == "cublas_fp16_tc") ? "fp16_tc+fp32_attn" : "fp32";
  rec.uses_tensor_core_expected = (cli.impl == "cublas_fp16_tc");
  rec.shape_desc = "B=" + std::to_string(B) + ",KV=" + std::to_string(valid_kv) +
                   ",D=" + std::to_string(D) + ",H=" + std::to_string(H) +
                   ",W=" + std::to_string(work_products);
  rec.denom_type = "product";
  rec.denom_count = work_products;
  rec.flops = 2.0 * static_cast<double>(work_products);
  rec.bytes_moved = static_cast<double>(x_elems * 2 + w_elems * 4 + kv_elems * 2) *
                    ((cli.impl == "cublas_fp16_tc") ? sizeof(__half) : sizeof(float));
  rec.grid_dim = (cli.impl == "cuda_core") ? "multi" : "multi_lib";
  rec.block_dim = "multi";
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = (cli.impl == "cublas_fp16_tc")
                  ? "MHA Batch Decode: FP16->FP32 TC/WMMA QKVO proj + FP16 KV-cache attn"
                  : ((cli.impl == "cublas_fp32")
                         ? "MHA Batch Decode: cuBLAS/hipBLAS pedantic FP32 (TC off) + FP32 KV attn"
                         : "MHA Batch Decode: pure FP32 CUDA/HIP Core");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
