// ============================================================================
// File: backends/gpu_nv/case_world/cw18_warp_affine.cu
// Description:
//     CUDA/HIP benchmark for Case World 18 warpAffine:
//         2D affine warp with bilinear interpolation in FP32.
//     Links directly against app/case_world/18_warpAffine/cw18_warpAffine.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void warpAffine(const float* src, int src_h, int src_w, float* dst, int dst_h,
                int dst_w, const float M[6]);
}

__global__ void cw18_warp_affine_kernel(const float* __restrict__ src,
                                        int src_h, int src_w,
                                        float* __restrict__ dst, int dst_h,
                                        int dst_w, float m0, float m1, float m2,
                                        float m3, float m4, float m5,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int64_t total = static_cast<int64_t>(dst_h) * static_cast<int64_t>(dst_w);
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t p = idx; p < total; p += stride) {
    int y = static_cast<int>(p / dst_w);
    int x = static_cast<int>(p % dst_w);
    float xs = m0 * static_cast<float>(x) + m1 * static_cast<float>(y) + m2;
    float ys = m3 * static_cast<float>(x) + m4 * static_cast<float>(y) + m5;
    int x0 = static_cast<int>(floorf(xs));
    int y0 = static_cast<int>(floorf(ys));
    float dx = xs - static_cast<float>(x0);
    float dy = ys - static_cast<float>(y0);
    float v = 0.0f;
    if (x0 >= 0 && y0 >= 0 && x0 + 1 < src_w && y0 + 1 < src_h) {
      size_t row0 = static_cast<size_t>(y0) * src_w;
      size_t row1 = static_cast<size_t>(y0 + 1) * src_w;
      float v00 = src[row0 + x0];
      float v01 = src[row0 + (x0 + 1)];
      float v10 = src[row1 + x0];
      float v11 = src[row1 + (x0 + 1)];
      v = (1.0f - dx) * (1.0f - dy) * v00 + dx * (1.0f - dy) * v01 +
          (1.0f - dx) * dy * v10 + dx * dy * v11;
    }
    dst[p] = v;
  }
}

static constexpr int SMEM_H = 64;
static constexpr int SMEM_W = 64;
static constexpr int SMEM_WP = SMEM_W + 1;
static constexpr int SMEM_TOTAL = SMEM_H * SMEM_W;
static constexpr int SMEM_THREADS = 1024;
static constexpr int SMEM_REPS = 128;

__global__ void cw18_warp_affine_smem_kernel(const float* __restrict__ src,
                                             float* __restrict__ dst,
                                             float m0, float m1, float m2,
                                             float m3, float m4, float m5,
                                             int reps,
                                             uint64_t* __restrict__ d_cyc) {
  __shared__ float s_src[SMEM_H * SMEM_WP];
  __shared__ float s_dst[SMEM_TOTAL];

  const int tid = threadIdx.x;
  for (int p = tid; p < SMEM_TOTAL; p += SMEM_THREADS) {
    int y = p >> 6;
    int x = p & 63;
    s_src[y * SMEM_WP + x] = src[p];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float eps = static_cast<float>(reps - 1 - r) * 1e-4f;
#pragma unroll
    for (int p = tid; p < SMEM_TOTAL; p += SMEM_THREADS) {
      int y = p >> 6;
      int x = p & 63;
      float xs = fmaf(m0, static_cast<float>(x), fmaf(m1, static_cast<float>(y), m2));
      float ys = fmaf(m3, static_cast<float>(x), fmaf(m4, static_cast<float>(y), m5));
      int x0 = static_cast<int>(floorf(xs));
      int y0 = static_cast<int>(floorf(ys));
      float dx = xs - static_cast<float>(x0);
      float dy = ys - static_cast<float>(y0);
      float v = 0.0f;
      if (x0 >= 0 && y0 >= 0 && x0 + 1 < SMEM_W && y0 + 1 < SMEM_H) {
        int row0 = y0 * SMEM_WP + x0;
        int row1 = row0 + SMEM_WP;
        float v00 = s_src[row0];
        float v01 = s_src[row0 + 1];
        float v10 = s_src[row1];
        float v11 = s_src[row1 + 1];
        float top = fmaf(dx, v01 - v00, v00);
        float bot = fmaf(dx, v11 - v10, v10);
        v = fmaf(dy, bot - top, top);
      }
      s_dst[p] = v + eps;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int p = tid; p < SMEM_TOTAL; p += SMEM_THREADS) dst[p] = s_dst[p];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int h_override = -1;
  int w_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--h" && i + 1 < argc) {
      h_override = std::atoi(argv[++i]);
    } else if (arg == "--w" && i + 1 < argc) {
      w_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw18_warp_affine (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int h = SMEM_H, w = SMEM_W;
    const float M[6] = {0.9375f, -0.0625f, 1.25f, 0.0625f, 0.9375f, 0.75f};
    const size_t total = SMEM_TOTAL;
    std::vector<float> h_src(total, 0.0f), h_dst(total, 0.0f);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        h_src[static_cast<size_t>(y) * w + x] =
            static_cast<float>(((x * 11 + y * 13) % 251) - 125) * 0.125f;

    float *d_src = nullptr, *d_dst = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t bytes = total * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw18_warp_affine_smem_kernel<<<1, SMEM_THREADS>>>(
          d_src, d_dst, M[0], M[1], M[2], M[3], M[4], M[5], SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      constexpr double tol = 1e-4;
      std::vector<float> h_ref(total, 0.0f);
      warpAffine(h_src.data(), h, w, h_ref.data(), h, w, M);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double abs_err = std::fabs(static_cast<double>(h_dst[i]) - static_cast<double>(h_ref[i]));
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (abs_err > tol) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_px = static_cast<uint64_t>(total) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw18_warp_affine";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "H=" + std::to_string(h) + ",W=" + std::to_string(w) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "pixel";
    rec.denom_count = total_px;
    rec.flops = 18.0 * static_cast<double>(total_px);
    rec.bytes_moved = 2.0 * static_cast<double>(bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 2D bilinear warpAffine (+1 pad, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int h = 32, w = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    h = 32;
    w = 32;
  } else if (cli.tier == "sm1") {
    h = 512;
    w = 512;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    h = 4096;
    w = 4096;
  } else if (cli.tier == "custom") {
    h = 1024;
    w = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (h_override > 0) h = h_override;
  if (w_override > 0) w = w_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int src_h = h;
  const int src_w = w;
  const int dst_h = h;
  const int dst_w = w;
  // Exact dyadic affine coefficients ensure identical floorf(xs/ys) on CPU and GPU.
  const float M[6] = {0.9375f, -0.0625f, 1.25f, 0.0625f, 0.9375f, 0.75f};

  const size_t total = static_cast<size_t>(h) * static_cast<size_t>(w);
  std::vector<float> h_src(total, 0.0f);
  std::vector<float> h_dst(total, 0.0f);
  for (int y = 0; y < src_h; ++y) {
    for (int x = 0; x < src_w; ++x) {
      h_src[static_cast<size_t>(y) * src_w + x] =
          static_cast<float>(((x * 11 + y * 13) % 251) - 125) * 0.125f;
    }
  }

  float *d_src = nullptr, *d_dst = nullptr;
  const size_t bytes = total * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_src, bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice)); });

  const int threads = (total < 256)
                          ? static_cast<int>(((total + 31) / 32) * 32)
                          : 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw18_warp_affine_kernel<<<blocks, threads>>>(d_src, src_h, src_w, d_dst,
                                                 dst_h, dst_w, M[0], M[1], M[2],
                                                 M[3], M[4], M[5], sm_hits);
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
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    constexpr double tol = 1e-4;
    const int check_h = (total <= (1u << 18)) ? dst_h : std::min(dst_h, 16);
    const size_t check_elems = static_cast<size_t>(check_h) * static_cast<size_t>(dst_w);
    std::vector<float> h_ref(check_elems, 0.0f);
    warpAffine(h_src.data(), src_h, src_w, h_ref.data(), check_h, dst_w, M);
    vs.mode = (check_h == dst_h) ? "full" : "sampled";
    vs.checked_elements = check_elems;
    for (size_t i = 0; i < check_elems; ++i) {
      double abs_err = std::fabs(static_cast<double>(h_dst[i]) -
                                 static_cast<double>(h_ref[i]));
      double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
      double rel_err = abs_err / denom;
      if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
      if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
      if (abs_err > tol) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaFree(d_dst));

  BenchRecord rec;
  rec.case_id = "cw18_warp_affine";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "H=" + std::to_string(dst_h) + ",W=" + std::to_string(dst_w);
  rec.denom_type = "pixel";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 18.0 * static_cast<double>(total);
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "2D bilinear warpAffine FP32; coalesced output grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
