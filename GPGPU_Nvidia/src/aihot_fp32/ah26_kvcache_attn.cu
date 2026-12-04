// ============================================================================
// File: GPGPU_Nvidia/src/aihot_fp32/ah26_kvcache_attn.cu
// Description:
//     CUDA/HIP benchmark for AH26 FP32/FP16 KV-Cache GQA Decode Attention:
//       Q, O    : [B, H_q, Dh] = [B, H_kv, G, Dh]  (G = H_q / H_kv)
//       K_cache : [B, H_kv, KV_max, Dh]
//       V_cache : [B, H_kv, KV_max, Dh]
//     Tracks:
//       - cuda_core      : FP32 GQA KV-Cache Decode Attention (TC=0)
//       - cublas_fp32    : cuBLAS/hipBLAS FP32 (TC=0) + FP32 Softmax
//       - cublas_fp16_tc : cuBLAS/hipBLAS FP16->FP32 TC/WMMA (GQA group GEMM)
//                          + FP32 Softmax
//     Links directly against app/aihot_fp32/ah26_kvcache_attn/ah26_kvcache_attn.c
//     (-DAIHOT_NO_MAIN).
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
int kvcache_attn_gqa_fp32(const float* Q, const float* K_cache,
                          const float* V_cache, float* O, int B, int H_q,
                          int H_kv, int KV_max, int kv_len, int Dh,
                          float scale);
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

// 1 block per (b, h_q)
__global__ void kvcache_gqa_fp32_kernel(const float* __restrict__ Q,
                                        const float* __restrict__ K_cache,
                                        const float* __restrict__ V_cache,
                                        float* __restrict__ O, int B, int H_q,
                                        int H_kv, int KV_max, int valid_kv,
                                        int Dh, float scale,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float smem[];
  float* s_q = smem;               // [Dh]
  float* s_scores = s_q + Dh;      // [valid_kv]
  __shared__ float s_buf[32];
  __shared__ float s_scalar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  const int G = H_q / H_kv;
  const int total_bhq = B * H_q;

  for (int bhq = blockIdx.x; bhq < total_bhq; bhq += gridDim.x) {
    const int b = bhq / H_q;
    const int hq = bhq - b * H_q;
    const int hkv = hq / G;

    const float* q = Q + static_cast<size_t>(bhq) * Dh;
    const float* Kb = K_cache + (static_cast<size_t>(b) * H_kv + hkv) * KV_max * Dh;
    const float* Vb = V_cache + (static_cast<size_t>(b) * H_kv + hkv) * KV_max * Dh;
    float* o = O + static_cast<size_t>(bhq) * Dh;

    for (int d = tid; d < Dh; d += blockDim.x) s_q[d] = q[d];
    __syncthreads();

    float lmax = -FLT_MAX;
    for (int t = tid; t < valid_kv; t += blockDim.x) {
      const float* kt = Kb + static_cast<size_t>(t) * Dh;
      float dot = 0.0f;
      for (int d = 0; d < Dh; ++d) dot = fmaf(s_q[d], kt[d], dot);
      float sc = dot * scale;
      s_scores[t] = sc;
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
    for (int t = tid; t < valid_kv; t += blockDim.x) {
      float e = expf(s_scores[t] - mx);
      s_scores[t] = e;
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
    for (int t = tid; t < valid_kv; t += blockDim.x) s_scores[t] *= inv;
    __syncthreads();

    for (int d = tid; d < Dh; d += blockDim.x) {
      float acc = 0.0f;
      for (int t = 0; t < valid_kv; ++t)
        acc = fmaf(s_scores[t], Vb[static_cast<size_t>(t) * Dh + d], acc);
      o[d] = acc;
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
    std::fprintf(stderr, "Unsupported --impl %s for ah26_kvcache_attn\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int B = 2, H_q = 4, H_kv = 2, KV_max = 16, kv_len = 15, Dh = 16;
  if (cli.tier == "upu") {
    B = 2; H_q = 4; H_kv = 2; KV_max = 16; kv_len = 15; Dh = 16;
  } else if (cli.tier == "sm1" || cli.tier == "smem") {
    B = 4; H_q = 8; H_kv = 2; KV_max = 32; kv_len = 31; Dh = 32;
  } else {
    // full tier: matches ah34_mla_decode (B=64, KV=512, H_q=16, GQA 4:1, Dh=128)
    B = 64; H_q = 16; H_kv = 4; KV_max = 512; kv_len = 511; Dh = 128;
  }

  const int G = H_q / H_kv;
  const int valid_kv = kv_len + 1;
  const int BHkv = B * H_kv;
  const int BHq = B * H_q;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));

  const size_t q_elems = static_cast<size_t>(BHq) * Dh;
  const size_t kv_elems = static_cast<size_t>(BHkv) * KV_max * Dh;
  const size_t s_elems = static_cast<size_t>(BHq) * valid_kv;

  std::vector<float> h_Q(q_elems), h_K(kv_elems), h_V(kv_elems), h_O(q_elems, 0.0f);
  for (size_t i = 0; i < q_elems; ++i)
    h_Q[i] = static_cast<float>((static_cast<int>((i * 7 + 3) % 13) - 6)) * 0.1f;
  for (size_t i = 0; i < kv_elems; ++i) {
    h_K[i] = static_cast<float>((static_cast<int>((i * 11 + 5) % 13) - 6)) * 0.1f;
    h_V[i] = static_cast<float>((static_cast<int>((i * 13 + 1) % 13) - 6)) * 0.1f;
  }

  float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr, *d_S = nullptr;
  __half *d_Q16 = nullptr, *d_K16 = nullptr, *d_V16 = nullptr, *d_P16 = nullptr;

  CUDA_CHECK(cudaMalloc(&d_Q, q_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_K, kv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_V, kv_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_O, q_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  });

  cublasHandle_t handle = nullptr;
  if (cli.impl != "cuda_core") {
    CUDA_CHECK(cudaMalloc(&d_S, s_elems * sizeof(float)));
    CUBLAS_CHECK(cublasCreate(&handle));
    if (cli.impl == "cublas_fp32") {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    } else {
      CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      CUDA_CHECK(cudaMalloc(&d_Q16, q_elems * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_K16, kv_elems * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_V16, kv_elems * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_P16, s_elems * sizeof(__half)));
      int b = dev.total_sms * 8;
      offline_weight_to_half_kernel<<<b, 256>>>(d_Q, d_Q16, q_elems);
      offline_weight_to_half_kernel<<<b, 256>>>(d_K, d_K16, kv_elems);
      offline_weight_to_half_kernel<<<b, 256>>>(d_V, d_V16, kv_elems);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  }

  const float alpha = 1.0f, beta0 = 0.0f;
  const size_t fp32_smem = static_cast<size_t>(Dh + valid_kv) * sizeof(float);

  auto run_forward = [&](uint32_t* sm_hits) {
    if (cli.impl == "cuda_core") {
      int blocks = std::min(BHq, dev.total_sms * 32);
      kvcache_gqa_fp32_kernel<<<blocks, (valid_kv <= 64 ? 64 : 256), fp32_smem>>>(
          d_Q, d_K, d_V, d_O, B, H_q, H_kv, KV_max, valid_kv, Dh, scale, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    } else if (cli.impl == "cublas_fp32") {
      // S[bhkv][G, valid_kv] = Q[bhkv][G, Dh] * K[bhkv][valid_kv, Dh]^T
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, G, Dh, &alpha, d_K,
          CUDA_R_32F, Dh, static_cast<long long>(KV_max) * Dh, d_Q, CUDA_R_32F,
          Dh, static_cast<long long>(G) * Dh, &beta0, d_S, CUDA_R_32F, valid_kv,
          static_cast<long long>(G) * valid_kv, BHkv,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      int sm_blocks = std::min(BHq, dev.total_sms * 32);
      row_softmax_scale_kernel<<<sm_blocks, (valid_kv <= 64 ? 64 : 256)>>>(
          d_S, nullptr, BHq, valid_kv, scale);
      CUDA_CHECK(cudaGetLastError());
      // O[bhkv][G, Dh] = P[bhkv][G, valid_kv] * V[bhkv][valid_kv, Dh]
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, G, valid_kv, &alpha, d_V,
          CUDA_R_32F, Dh, static_cast<long long>(KV_max) * Dh, d_S, CUDA_R_32F,
          valid_kv, static_cast<long long>(G) * valid_kv, &beta0, d_O,
          CUDA_R_32F, Dh, static_cast<long long>(G) * Dh, BHkv,
          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    } else {
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, valid_kv, G, Dh, &alpha, d_K16,
          CUDA_R_16F, Dh, static_cast<long long>(KV_max) * Dh, d_Q16,
          CUDA_R_16F, Dh, static_cast<long long>(G) * Dh, &beta0, d_S,
          CUDA_R_32F, valid_kv, static_cast<long long>(G) * valid_kv, BHkv,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      int sm_blocks = std::min(BHq, dev.total_sms * 32);
      row_softmax_scale_kernel<<<sm_blocks, (valid_kv <= 64 ? 64 : 256)>>>(
          d_S, d_P16, BHq, valid_kv, scale);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, Dh, G, valid_kv, &alpha, d_V16,
          CUDA_R_16F, Dh, static_cast<long long>(KV_max) * Dh, d_P16,
          CUDA_R_16F, valid_kv, static_cast<long long>(G) * valid_kv, &beta0,
          d_O, CUDA_R_32F, Dh, static_cast<long long>(G) * Dh, BHkv,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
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
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
  });

  // Work products = 2 * B * H_q * valid_kv * Dh (QK^T + PV MACs)
  const uint64_t work_products =
      2ULL * static_cast<uint64_t>(BHq) * static_cast<uint64_t>(valid_kv) *
      static_cast<uint64_t>(Dh);

  VerifyStats vs;
  vs.total_elements = q_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 5e-3 : 1e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 5e-3 : 1e-4;
    const int b_chk = (work_products <= 20000000ULL) ? B : std::min(B, 4);
    const size_t chk_elems = static_cast<size_t>(b_chk) * H_q * Dh;
    std::vector<float> ref_O(chk_elems, 0.0f);
    int rc = kvcache_attn_gqa_fp32(h_Q.data(), h_K.data(), h_V.data(),
                                   ref_O.data(), b_chk, H_q, H_kv, KV_max,
                                   kv_len, Dh, scale);
    vs.mode = (b_chk == B) ? "full" : "batch_prefix_4";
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
  rec.case_id = "ah26_kvcache_attn";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = (cli.impl == "cublas_fp16_tc") ? "fp16_in_fp32_acc" : "fp32";
  rec.uses_tensor_core_expected = (cli.impl == "cublas_fp16_tc");
  rec.shape_desc = "B=" + std::to_string(B) + ",Hq=" + std::to_string(H_q) +
                   ",Hkv=" + std::to_string(H_kv) + ",KV=" + std::to_string(valid_kv) +
                   ",Dh=" + std::to_string(Dh);
  rec.denom_type = "product";
  rec.denom_count = work_products;
  rec.flops = 2.0 * static_cast<double>(work_products);
  rec.bytes_moved = static_cast<double>(q_elems * 2 + kv_elems * 2) *
                    ((cli.impl == "cublas_fp16_tc") ? sizeof(__half) : sizeof(float));
  rec.grid_dim = (cli.impl == "cuda_core") ? "multi" : "lib";
  rec.block_dim = (cli.impl == "cuda_core") ? "256" : "lib";
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = (cli.impl == "cublas_fp16_tc")
                  ? "KV-Cache GQA Decode Attention: FP16->FP32 TC/WMMA group GEMM + FP32 softmax"
                  : ((cli.impl == "cublas_fp32")
                         ? "KV-Cache GQA Decode Attention: FP32 cuBLAS/hipBLAS (TC off) + FP32 softmax"
                         : "KV-Cache GQA Decode Attention: pure FP32 CUDA/HIP Core");

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
