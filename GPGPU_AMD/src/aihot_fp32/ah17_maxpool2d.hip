// ============================================================================
// File: app/gpu/aihot_fp32/ah17_maxpool2d.cu
// Description:
//     CUDA benchmark for AH17 MaxPool2D NCHW (FP32, no padding).
//     Links directly against app/aihot_fp32/ah17_maxpool2d/ah17_maxpool2d.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void maxpool2d_fp32(const float* in, float* out, int n, int c, int h, int w,
                    int kh, int kw, int sh, int sw);
}

namespace {

__global__ void maxpool2d_fp32_kernel(const float* __restrict__ in,
                                      float* __restrict__ out, int nc, int h,
                                      int w, int oh, int ow, int kh, int kw,
                                      int sh, int sw, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const size_t total_out = static_cast<size_t>(nc) * oh * ow;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t hw = static_cast<size_t>(h) * w;
  const size_t ohw = static_cast<size_t>(oh) * ow;

  for (size_t idx = tid; idx < total_out; idx += stride) {
    const size_t plane = idx / ohw;
    const size_t rem = idx - plane * ohw;
    const int y = static_cast<int>(rem / static_cast<size_t>(ow));
    const int x = static_cast<int>(rem - static_cast<size_t>(y) * ow);

    const float* base = in + plane * hw + static_cast<size_t>(y * sh) * w + x * sw;
    float mv = base[0];
    for (int i = 0; i < kh; ++i) {
      const float* row = base + static_cast<size_t>(i) * w;
      for (int j = 0; j < kw; ++j) {
        float v = row[j];
        if (v > mv) mv = v;
      }
    }
    out[idx] = mv;
  }
}

constexpr int SMEM_C = 16;
constexpr int SMEM_H = 16;
constexpr int SMEM_W = 16;
constexpr int SMEM_W_PAD = SMEM_W + 1;  // +1 padding reduces SMEM/LDS bank conflicts
constexpr int SMEM_OH = SMEM_H / 2;     // 8
constexpr int SMEM_OW = SMEM_W / 2;     // 8
constexpr int SMEM_IN_ELEMS = SMEM_C * SMEM_H * SMEM_W;      // 4096
constexpr int SMEM_OUT_ELEMS = SMEM_C * SMEM_OH * SMEM_OW;   // 1024
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void maxpool2d_fp32_smem_kernel(const float* __restrict__ in,
                                           float* __restrict__ out, int reps,
                                           uint64_t* __restrict__ d_cyc) {
  __shared__ float s_in[SMEM_C * SMEM_H * SMEM_W_PAD];
  __shared__ float s_out[SMEM_OUT_ELEMS];

  const int tid = threadIdx.x;
  for (int idx = tid; idx < SMEM_IN_ELEMS; idx += SMEM_THREADS) {
    const int plane_row = idx >> 4;  // idx / 16
    const int col = idx & 15;
    s_in[plane_row * SMEM_W_PAD + col] = in[idx];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int idx0 = tid;
  const int idx1 = tid + SMEM_THREADS;
  const int plane0 = idx0 >> 6, rem0 = idx0 & 63, y0 = rem0 >> 3, x0 = rem0 & 7;
  const int r00 = (plane0 * SMEM_H + (y0 << 1)) * SMEM_W_PAD + (x0 << 1);
  const int r01 = r00 + SMEM_W_PAD;
  const int plane1 = idx1 >> 6, rem1 = idx1 & 63, y1 = rem1 >> 3, x1 = rem1 & 7;
  const int r10 = (plane1 * SMEM_H + (y1 << 1)) * SMEM_W_PAD + (x1 << 1);
  const int r11 = r10 + SMEM_W_PAD;

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float delta = static_cast<float>(reps - 1 - rep) * 1e-4f;
    float a0 = fmaxf(s_in[r00], s_in[r00 + 1]);
    float a1 = fmaxf(s_in[r01], s_in[r01 + 1]);
    s_out[idx0] = fmaxf(a0, a1) + delta;

    float b0 = fmaxf(s_in[r10], s_in[r10 + 1]);
    float b1 = fmaxf(s_in[r11], s_in[r11 + 1]);
    s_out[idx1] = fmaxf(b0, b1) + delta;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int idx = tid; idx < SMEM_OUT_ELEMS; idx += SMEM_THREADS) {
    out[idx] = s_out[idx];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, c_ov = -1, h_ov = -1, w_ov = -1;
  int kh = 2, kw = 2, sh = 2, sw = 2;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--c" && i + 1 < argc) {
      c_ov = std::atoi(argv[++i]);
    } else if (arg == "--h" && i + 1 < argc) {
      h_ov = std::atoi(argv[++i]);
    } else if (arg == "--w" && i + 1 < argc) {
      w_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah17_maxpool2d\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int n = 1, c = SMEM_C, h = SMEM_H, w = SMEM_W;
    const size_t in_elems = SMEM_IN_ELEMS;
    const size_t out_elems = SMEM_OUT_ELEMS;
    std::vector<float> h_in(in_elems), h_out(out_elems, 0.0f);
    for (size_t i = 0; i < in_elems; ++i) {
      h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }

    float *d_in = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      maxpool2d_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_in, d_out, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems;
    if (cli.verify) {
      std::vector<float> h_ref(out_elems, 0.0f);
      maxpool2d_fp32(h_in.data(), h_ref.data(), n, c, h, w, 2, 2, 2, 2);
      vs.mode = "full";
      vs.checked_elements = out_elems;
      for (size_t i = 0; i < out_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0) ++vs.mismatch_count;
      }
      vs.max_rel_err = vs.max_abs_err;
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah17_maxpool2d";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "C=" + std::to_string(SMEM_C) + ",H=" + std::to_string(SMEM_H) +
                     ",W=" + std::to_string(SMEM_W) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(in_elems) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = static_cast<double>(out_elems) * 3.0 * static_cast<double>(SMEM_REPS);
    rec.bytes_moved = static_cast<double>(in_elems + out_elems) * sizeof(float) *
                      static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 2x2 stride-2 FP32 MaxPool2D (+1 pad, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 1, c = 1, h = 8, w = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 1;
    c = 1;
    h = 8;
    w = 8;
  } else if (cli.tier == "sm1") {
    n = 1;
    c = 64;
    h = 64;
    w = 64;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16;
    c = 64;
    h = 128;
    w = 128;
  } else if (cli.tier == "custom") {
    n = 4;
    c = 32;
    h = 128;
    w = 128;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (c_ov > 0) c = c_ov;
  if (h_ov > 0) h = h_ov;
  if (w_ov > 0) w = w_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int oh = (h - kh) / sh + 1;
  const int ow = (w - kw) / sw + 1;
  const size_t in_elems = static_cast<size_t>(n) * c * h * w;
  const size_t out_elems = static_cast<size_t>(n) * c * oh * ow;

  std::vector<float> h_in(in_elems), h_out(out_elems, 0.0f);
  for (size_t i = 0; i < in_elems; ++i) {
    h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  const int threads = (out_elems <= 64) ? 64 : 256;
  int blocks = static_cast<int>((out_elems + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    maxpool2d_fp32_kernel<<<blocks, threads>>>(d_in, d_out, n * c, h, w, oh, ow,
                                               kh, kw, sh, sw, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = out_elems;
  if (cli.verify) {
    std::vector<float> h_ref(out_elems, 0.0f);
    maxpool2d_fp32(h_in.data(), h_ref.data(), n, c, h, w, kh, kw, sh, sw);
    vs.mode = "full";
    vs.checked_elements = out_elems;
    for (size_t i = 0; i < out_elems; ++i) {
      double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
      if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      if (diff > 0.0) ++vs.mismatch_count;
    }
    vs.max_rel_err = vs.max_abs_err;
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah17_maxpool2d";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",C=" + std::to_string(c) +
                   ",H=" + std::to_string(h) + ",W=" + std::to_string(w);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(in_elems);
  rec.flops = static_cast<double>(out_elems) * static_cast<double>(kh * kw - 1);
  rec.bytes_moved = (static_cast<double>(in_elems) + static_cast<double>(out_elems)) *
                    sizeof(float);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "NCHW 2x2 stride-2 FP32 MaxPool2D (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
