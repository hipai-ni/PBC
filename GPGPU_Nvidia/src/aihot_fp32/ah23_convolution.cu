// ============================================================================
// File: app/gpu/aihot_fp32/ah23_convolution.cu
// Description:
//     CUDA benchmark for AH23 2D Convolution NCHW 3x3 valid (FP32 / FP16 TC).
//     Tracks:
//       - cuda_core      : direct NCHW 3x3 FP32 conv2d kernel (TC=0)
//       - cublas_fp32    : im2col + cuBLAS SGEMM CUBLAS_PEDANTIC_MATH (TC=0)
//       - cublas_fp16_tc : im2col_fp16 + cuBLAS GemmEx FP16->FP32 (TC enabled)
//     Links directly against app/aihot_fp32/ah23_convolution/ah23_convolution.c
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
void convolution_fp32(const float* in, const float* weight, float* out,
                      float* col, int n, int c, int h, int w, int oc, int kh,
                      int kw);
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

// Direct NCHW 2D convolution kernel (pure FP32 CUDA Core)
__global__ void conv2d_direct_fp32_kernel(const float* __restrict__ in,
                                          const float* __restrict__ weight,
                                          float* __restrict__ out, int n, int c,
                                          int h, int w, int oc, int oh, int ow,
                                          int kh, int kw, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const size_t total = static_cast<size_t>(n) * oc * oh * ow;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const int kdim = c * kh * kw;
  const size_t ohw = static_cast<size_t>(oh) * ow;

  for (size_t idx = tid; idx < total; idx += stride) {
    const int ow_i = static_cast<int>(idx % static_cast<size_t>(ow));
    size_t tmp = idx / static_cast<size_t>(ow);
    const int oh_i = static_cast<int>(tmp % static_cast<size_t>(oh));
    tmp /= static_cast<size_t>(oh);
    const int oc_i = static_cast<int>(tmp % static_cast<size_t>(oc));
    const int ni = static_cast<int>(tmp / static_cast<size_t>(oc));

    const float* in_n = in + static_cast<size_t>(ni) * c * h * w;
    const float* w_oc = weight + static_cast<size_t>(oc_i) * kdim;
    float sum = 0.0f;
    for (int ci = 0; ci < c; ++ci) {
      const float* in_c = in_n + static_cast<size_t>(ci) * h * w +
                          static_cast<size_t>(oh_i) * w + ow_i;
      const float* w_c = w_oc + ci * kh * kw;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float* in_r = in_c + i * w;
        const float* w_r = w_c + i * 3;
        sum += in_r[0] * w_r[0] + in_r[1] * w_r[1] + in_r[2] * w_r[2];
      }
    }
    out[(static_cast<size_t>(ni) * oc + oc_i) * ohw +
        static_cast<size_t>(oh_i) * ow + ow_i] = sum;
  }
}

// Batched im2col: [N, C, H, W] -> [K, N*oh*ow] (so 1 big GEMM covers all N!)
// Actually keep exact per-batch layout [N, K, oh*ow] so strided batched GEMM
// writes directly into [N, OC, oh*ow]!
__global__ void im2col_batched_fp32_kernel(const float* __restrict__ in,
                                           float* __restrict__ col, int n,
                                           int c, int h, int w, int oh, int ow,
                                           int kh, int kw) {
  const int ohw = oh * ow;
  const int kdim = c * kh * kw;
  const size_t total = static_cast<size_t>(n) * kdim * ohw;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

  for (size_t idx = tid; idx < total; idx += stride) {
    const int pos = static_cast<int>(idx % static_cast<size_t>(ohw));
    size_t tmp = idx / static_cast<size_t>(ohw);
    const int k = static_cast<int>(tmp % static_cast<size_t>(kdim));
    const int ni = static_cast<int>(tmp / static_cast<size_t>(kdim));

    const int oh_i = pos / ow;
    const int ow_i = pos - oh_i * ow;
    const int kw_i = k % kw;
    const int kt = k / kw;
    const int kh_i = kt % kh;
    const int ci = kt / kh;

    col[idx] = in[((static_cast<size_t>(ni) * c + ci) * h + (oh_i + kh_i)) * w +
                  (ow_i + kw_i)];
  }
}

__global__ void im2col_batched_fp16_kernel(const float* __restrict__ in,
                                           __half* __restrict__ col, int n,
                                           int c, int h, int w, int oh, int ow,
                                           int kh, int kw) {
  const int ohw = oh * ow;
  const int kdim = c * kh * kw;
  const size_t total = static_cast<size_t>(n) * kdim * ohw;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

  for (size_t idx = tid; idx < total; idx += stride) {
    const int pos = static_cast<int>(idx % static_cast<size_t>(ohw));
    size_t tmp = idx / static_cast<size_t>(ohw);
    const int k = static_cast<int>(tmp % static_cast<size_t>(kdim));
    const int ni = static_cast<int>(tmp / static_cast<size_t>(kdim));

    const int oh_i = pos / ow;
    const int ow_i = pos - oh_i * ow;
    const int kw_i = k % kw;
    const int kt = k / kw;
    const int kh_i = kt % kh;
    const int ci = kt / kh;

    col[idx] = __float2half(
        in[((static_cast<size_t>(ni) * c + ci) * h + (oh_i + kh_i)) * w +
           (ow_i + kw_i)]);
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

constexpr int SMEM_C = 8;
constexpr int SMEM_OC = 8;
constexpr int SMEM_H = 18;
constexpr int SMEM_W = 18;
constexpr int SMEM_OH = SMEM_H - 2;  // 16
constexpr int SMEM_OW = SMEM_W - 2;  // 16
constexpr int SMEM_THREADS = 256;
constexpr int SMEM_REPS = 64;

__global__ void conv2d_smem_fp32_kernel(const float* __restrict__ in,
                                        const float* __restrict__ weight,
                                        float* __restrict__ out,
                                        uint64_t* __restrict__ d_cyc) {
  constexpr int IN_ELEMS = SMEM_C * SMEM_H * SMEM_W;     // 2592 (10.125 KB)
  constexpr int W_ELEMS = SMEM_OC * SMEM_C * 9;          // 576  (2.25 KB)
  constexpr int OUT_ELEMS = SMEM_OC * SMEM_OH * SMEM_OW; // 2048 (8.0 KB)
  __shared__ float s_in[IN_ELEMS];
  __shared__ float s_w[W_ELEMS];
  __shared__ float s_out[OUT_ELEMS];

  const int tid = threadIdx.x;
  for (int i = tid; i < IN_ELEMS; i += SMEM_THREADS) s_in[i] = in[i];
  for (int i = tid; i < W_ELEMS; i += SMEM_THREADS) s_w[i] = weight[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int oh_i = tid >> 4;   // 0..15 (256 threads cover 16x16 spatial positions)
  const int ow_i = tid & 15;   // 0..15

#pragma unroll 1
  for (int rep = 0; rep < SMEM_REPS; ++rep) {
    float acc[SMEM_OC];
#pragma unroll
    for (int oc_i = 0; oc_i < SMEM_OC; ++oc_i) acc[oc_i] = 0.0f;

    for (int ci = 0; ci < SMEM_C; ++ci) {
      const int in_c_off = ci * (SMEM_H * SMEM_W) + oh_i * SMEM_W + ow_i;
      float p00 = s_in[in_c_off + 0], p01 = s_in[in_c_off + 1], p02 = s_in[in_c_off + 2];
      float p10 = s_in[in_c_off + SMEM_W + 0], p11 = s_in[in_c_off + SMEM_W + 1], p12 = s_in[in_c_off + SMEM_W + 2];
      float p20 = s_in[in_c_off + 2 * SMEM_W + 0], p21 = s_in[in_c_off + 2 * SMEM_W + 1], p22 = s_in[in_c_off + 2 * SMEM_W + 2];
#pragma unroll
      for (int oc_i = 0; oc_i < SMEM_OC; ++oc_i) {
        const int w_c_off = oc_i * (SMEM_C * 9) + ci * 9;
        float s = acc[oc_i];
        s = fmaf(p00, s_w[w_c_off + 0], s);
        s = fmaf(p01, s_w[w_c_off + 1], s);
        s = fmaf(p02, s_w[w_c_off + 2], s);
        s = fmaf(p10, s_w[w_c_off + 3], s);
        s = fmaf(p11, s_w[w_c_off + 4], s);
        s = fmaf(p12, s_w[w_c_off + 5], s);
        s = fmaf(p20, s_w[w_c_off + 6], s);
        s = fmaf(p21, s_w[w_c_off + 7], s);
        s = fmaf(p22, s_w[w_c_off + 8], s);
        acc[oc_i] = s;
      }
    }
#pragma unroll
    for (int oc_i = 0; oc_i < SMEM_OC; ++oc_i) {
      s_out[oc_i * (SMEM_OH * SMEM_OW) + tid] = acc[oc_i];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < OUT_ELEMS; i += SMEM_THREADS) out[i] = s_out[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, c_ov = -1, oc_ov = -1, h_ov = -1, w_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--c" && i + 1 < argc) {
      c_ov = std::atoi(argv[++i]);
    } else if (arg == "--oc" && i + 1 < argc) {
      oc_ov = std::atoi(argv[++i]);
    } else if (arg == "--h" && i + 1 < argc) {
      h_ov = std::atoi(argv[++i]);
    } else if (arg == "--w" && i + 1 < argc) {
      w_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core" && cli.impl != "cublas_fp32" &&
      cli.impl != "cublas_fp16_tc") {
    std::fprintf(stderr, "Unsupported --impl %s for ah23_convolution\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int n = 1;
    constexpr int c = SMEM_C;
    constexpr int oc = SMEM_OC;
    constexpr int h = SMEM_H;
    constexpr int w = SMEM_W;
    constexpr int kh = 3;
    constexpr int kw = 3;
    constexpr int oh = SMEM_OH;
    constexpr int ow = SMEM_OW;
    constexpr int ohw = oh * ow;
    constexpr int kdim = c * kh * kw;
    constexpr size_t in_elems = static_cast<size_t>(n) * c * h * w;
    constexpr size_t w_elems = static_cast<size_t>(oc) * kdim;
    constexpr size_t out_elems = static_cast<size_t>(n) * oc * ohw;
    constexpr uint64_t macs_per_rep =
        static_cast<uint64_t>(out_elems) * static_cast<uint64_t>(kdim);

    std::vector<float> h_in(in_elems), h_w(w_elems), h_out(out_elems, 0.0f);
    for (size_t i = 0; i < in_elems; ++i) {
      h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }
    for (size_t i = 0; i < w_elems; ++i) {
      h_w[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
    }

    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      conv2d_smem_fp32_kernel<<<1, SMEM_THREADS>>>(d_in, d_w, d_out, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems;
    if (cli.verify) {
      const double tol_abs = 1e-4;
      const double tol_rel = 1e-4;
      std::vector<float> h_col(static_cast<size_t>(kdim) * ohw);
      std::vector<float> h_ref(out_elems, 0.0f);
      convolution_fp32(h_in.data(), h_w.data(), h_ref.data(), h_col.data(),
                       n, c, h, w, oc, kh, kw);
      vs.mode = "full";
      vs.checked_elements = out_elems;
      for (size_t i = 0; i < out_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        double denom = std::fabs(static_cast<double>(h_ref[i]));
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

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t total_macs = static_cast<uint64_t>(SMEM_REPS) * macs_per_rep;
    BenchRecord rec;
    rec.case_id = "ah23_convolution";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=1,C=" + std::to_string(c) + ",OC=" + std::to_string(oc) +
                     ",H=" + std::to_string(h) + ",W=" + std::to_string(w) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "product";
    rec.denom_count = total_macs;
    rec.flops = 2.0 * static_cast<double>(total_macs);
    rec.bytes_moved = static_cast<double>(SMEM_REPS) *
                      static_cast<double>(in_elems + w_elems + out_elems) *
                      sizeof(float);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem tier: NCHW 3x3 valid FP32 conv2d resident in 20.4KB SMEM/LDS, 64 reps, clock64()";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 1, c = 2, oc = 2, h = 6, w = 6;
  const int kh = 3, kw = 3;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 1;
    c = 2;
    oc = 2;
    h = 6;
    w = 6;
  } else if (cli.tier == "sm1") {
    n = 1;
    c = 32;
    oc = 32;
    h = 34;
    w = 34;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16;
    c = 256;
    oc = 256;
    h = 34;
    w = 34;
  } else if (cli.tier == "custom") {
    n = 4;
    c = 32;
    oc = 32;
    h = 66;
    w = 66;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (c_ov > 0) c = c_ov;
  if (oc_ov > 0) oc = oc_ov;
  if (h_ov > 0) h = h_ov;
  if (w_ov > 0) w = w_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int oh = h - kh + 1;
  const int ow = w - kw + 1;
  const int ohw = oh * ow;
  const int kdim = c * kh * kw;
  const size_t in_elems = static_cast<size_t>(n) * c * h * w;
  const size_t w_elems = static_cast<size_t>(oc) * kdim;
  const size_t out_elems = static_cast<size_t>(n) * oc * ohw;
  const size_t col_elems = static_cast<size_t>(n) * kdim * ohw;
  const uint64_t total_macs = static_cast<uint64_t>(out_elems) * static_cast<uint64_t>(kdim);

  std::vector<float> h_in(in_elems), h_w(w_elems), h_out(out_elems, 0.0f);
  for (size_t i = 0; i < in_elems; ++i) {
    h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }
  for (size_t i = 0; i < w_elems; ++i) {
    h_w[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
  }

  float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_w, w_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), w_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  int active_sms = -1;
  std::string grid_str = "lib";
  std::string block_str = "lib";
  TimingStats timing;
  std::string notes;
  std::string precision = "fp32";
  bool uses_tc = false;

  if (cli.impl == "cuda_core") {
    const int threads = (out_elems <= 64) ? 64 : 256;
    int blocks = static_cast<int>((out_elems + threads - 1) / threads);
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
    grid_str = std::to_string(blocks);
    block_str = std::to_string(threads);

    auto launch = [&](uint32_t* sm_hits) {
      conv2d_direct_fp32_kernel<<<blocks, threads>>>(d_in, d_w, d_out, n, c, h, w,
                                                     oc, oh, ow, kh, kw, sm_hits);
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
    notes = "direct NCHW 3x3 valid FP32 conv2d (CUDA Core)";
  } else if (cli.impl == "cublas_fp32") {
    float* d_col = nullptr;
    CUDA_CHECK(cudaMalloc(&d_col, col_elems * sizeof(float)));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

    const int threads = 256;
    int blocks = static_cast<int>((col_elems + threads - 1) / threads);
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (blocks < 1) blocks = 1;

    const float alpha = 1.0f, beta = 0.0f;
    // Row-major out[oc, ohw] = weight[oc, kdim] * col[kdim, ohw]
    // Col-major: out^T[ohw, oc] = col^T[ohw, kdim] * weight^T[kdim, oc]
    auto launch = [&]() {
      im2col_batched_fp32_kernel<<<blocks, threads>>>(d_in, d_col, n, c, h, w,
                                                      oh, ow, kh, kw);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasSgemmStridedBatched(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, ohw, oc, kdim, &alpha, d_col, ohw,
          static_cast<long long>(kdim) * ohw, d_w, kdim, 0, &beta, d_out, ohw,
          static_cast<long long>(oc) * ohw, n));
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_col));
    notes = "im2col + cuBLAS SGEMM strided-batched with CUBLAS_PEDANTIC_MATH (TC disabled)";
  } else {
    precision = "fp16_in_fp32_acc";
    uses_tc = true;
    __half *d_col_h = nullptr, *d_w_h = nullptr;
    CUDA_CHECK(cudaMalloc(&d_col_h, col_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w_h, w_elems * sizeof(__half)));
    {
      int wb = static_cast<int>((w_elems + 255) / 256);
      if (wb > dev.total_sms * 16) wb = dev.total_sms * 16;
      if (wb < 1) wb = 1;
      offline_weight_to_half<<<wb, 256>>>(d_w, d_w_h, w_elems);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const int threads = 256;
    int blocks = static_cast<int>((col_elems + threads - 1) / threads);
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (blocks < 1) blocks = 1;

    const float alpha = 1.0f, beta = 0.0f;
    auto launch = [&]() {
      im2col_batched_fp16_kernel<<<blocks, threads>>>(d_in, d_col_h, n, c, h, w,
                                                      oh, ow, kh, kw);
      CUDA_CHECK(cudaGetLastError());
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, ohw, oc, kdim, &alpha, d_col_h,
          CUDA_R_16F, ohw, static_cast<long long>(kdim) * ohw, d_w_h,
          CUDA_R_16F, kdim, 0, &beta, d_out, CUDA_R_32F, ohw,
          static_cast<long long>(oc) * ohw, n, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    if (cli.ncu_mode) {
      launch();
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_col_h));
    CUDA_CHECK(cudaFree(d_w_h));
    notes = "im2col_fp16 + cuBLAS GemmStridedBatchedEx FP16->FP32 (Tensor Core)";
  }

  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = out_elems;
  if (cli.verify) {
    const double tol_abs = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 1e-4;
    const double tol_rel = (cli.impl == "cublas_fp16_tc") ? 2e-2 : 1e-4;
    const int check_n = (total_macs <= 200000000ULL) ? n : 1;
    std::vector<float> h_col(static_cast<size_t>(kdim) * ohw);
    std::vector<float> h_ref(static_cast<size_t>(check_n) * oc * ohw, 0.0f);
    convolution_fp32(h_in.data(), h_w.data(), h_ref.data(), h_col.data(),
                     check_n, c, h, w, oc, kh, kw);
    vs.mode = (check_n == n) ? "full" : "batch0";
    vs.checked_elements = h_ref.size();
    for (size_t i = 0; i < h_ref.size(); ++i) {
      double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
      double denom = std::fabs(static_cast<double>(h_ref[i]));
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

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah23_convolution";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = precision;
  rec.uses_tensor_core_expected = uses_tc;
  rec.shape_desc = "N=" + std::to_string(n) + ",C=" + std::to_string(c) +
                   ",OC=" + std::to_string(oc) + ",H=" + std::to_string(h) +
                   ",W=" + std::to_string(w);
  rec.denom_type = "product";
  rec.denom_count = total_macs;
  rec.flops = 2.0 * static_cast<double>(total_macs);
  rec.bytes_moved = (static_cast<double>(in_elems) + static_cast<double>(w_elems) +
                     static_cast<double>(out_elems)) *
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
