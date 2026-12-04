// ============================================================================
// File: backends/gpu_nv/case_world/cw12_stencil.cu
// Description:
//     CUDA/HIP benchmark for Case World 12 Stencil:
//         2D 5-point Jacobi stencil in FP32 with edge clamp to center cell.
//     Links directly against app/case_world/12_Stencil/cw12_Stencil.c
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
void Stencil(const float* in, float* out, int h, int w);
}

__global__ void cw12_stencil_kernel(const float* __restrict__ in,
                                    float* __restrict__ out, int h, int w,
                                    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int64_t total = static_cast<int64_t>(h) * static_cast<int64_t>(w);
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t p = idx; p < total; p += stride) {
    int i = static_cast<int>(p / w);
    int j = static_cast<int>(p % w);
    float c = in[p];
    float n = (i > 0) ? in[p - w] : c;
    float s = (i < h - 1) ? in[p + w] : c;
    float e = (j < w - 1) ? in[p + 1] : c;
    float ww = (j > 0) ? in[p - 1] : c;
    out[p] = 0.2f * (c + n + s + e + ww);
  }
}

static constexpr int SMEM_H = 64;
static constexpr int SMEM_W = 64;
static constexpr int SMEM_WP = SMEM_W + 1;
static constexpr int SMEM_TOTAL = SMEM_H * SMEM_W;  // 4096
static constexpr int SMEM_THREADS = 1024;
static constexpr int SMEM_REPS = 128;

__global__ void cw12_stencil_smem_kernel(const float* __restrict__ in,
                                         float* __restrict__ out, int reps,
                                         uint64_t* __restrict__ d_cyc) {
  __shared__ float s_in[SMEM_H * SMEM_WP];
  __shared__ float s_out[SMEM_TOTAL];

  const int tid = threadIdx.x;
  for (int p = tid; p < SMEM_TOTAL; p += SMEM_THREADS) {
    int i = p >> 6;
    int j = p & 63;
    s_in[i * SMEM_WP + j] = in[p];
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
      int i = p >> 6;
      int j = p & 63;
      int idx = i * SMEM_WP + j;
      float c = s_in[idx] + eps;
      float n = (i > 0) ? s_in[idx - SMEM_WP] : c;
      float s = (i < SMEM_H - 1) ? s_in[idx + SMEM_WP] : c;
      float e = (j < SMEM_W - 1) ? s_in[idx + 1] : c;
      float ww = (j > 0) ? s_in[idx - 1] : c;
      s_out[p] = 0.2f * (c + n + s + e + ww);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int p = tid; p < SMEM_TOTAL; p += SMEM_THREADS) out[p] = s_out[p];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw12_stencil (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int h = SMEM_H, w = SMEM_W;
    const size_t total = SMEM_TOTAL;
    std::vector<float> h_in(total, 0.0f), h_out(total, 0.0f);
    for (int i = 0; i < h; ++i) {
      for (int j = 0; j < w; ++j) {
        h_in[static_cast<size_t>(i) * w + j] =
            static_cast<float>(((i * 7 - j * 5 + 3) % 37) - 18) * 0.25f;
      }
    }

    float *d_in = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t bytes = total * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw12_stencil_smem_kernel<<<1, SMEM_THREADS>>>(d_in, d_out, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      constexpr double tol = 1e-4;
      std::vector<float> h_ref(total, 0.0f);
      Stencil(h_in.data(), h_ref.data(), h, w);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double abs_err = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (abs_err > tol) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_cells = static_cast<uint64_t>(total) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw12_stencil";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "H=" + std::to_string(h) + ",W=" + std::to_string(w) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "cell";
    rec.denom_count = total_cells;
    rec.flops = 5.0 * static_cast<double>(total_cells);
    rec.bytes_moved = 2.0 * static_cast<double>(bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 2D 5-point Jacobi stencil (+1 pad, clock64)";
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

  const size_t total = static_cast<size_t>(h) * static_cast<size_t>(w);
  std::vector<float> h_in(total, 0.0f);
  std::vector<float> h_out(total, 0.0f);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; ++j) {
      h_in[static_cast<size_t>(i) * w + j] =
          static_cast<float>(((i * 7 - j * 5 + 3) % 37) - 18) * 0.25f;
    }
  }

  float *d_in = nullptr, *d_out = nullptr;
  const size_t bytes = total * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice)); });

  const int threads = (total < 256)
                          ? static_cast<int>(((total + 31) / 32) * 32)
                          : 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw12_stencil_kernel<<<blocks, threads>>>(d_in, d_out, h, w, sm_hits);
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
      [&]() { CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    constexpr double tol = 1e-4;
    if (total <= (1u << 18)) {
      std::vector<float> h_ref(total, 0.0f);
      Stencil(h_in.data(), h_ref.data(), h, w);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double abs_err = std::fabs(static_cast<double>(h_out[i]) -
                                   static_cast<double>(h_ref[i]));
        double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        double rel_err = abs_err / denom;
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
        if (abs_err > tol) ++vs.mismatch_count;
      }
    } else {
      // Sample top and bottom bands via exact C Stencil() while avoiding artificial
      // slice-boundary clamp mismatches.
      const int band = std::min(h, 32);
      std::vector<float> h_ref_top(static_cast<size_t>(band) * w, 0.0f);
      Stencil(h_in.data(), h_ref_top.data(), band, w);
      const int top_valid = (band < h) ? (band - 1) : band;
      for (int i = 0; i < top_valid; ++i) {
        for (int j = 0; j < w; ++j) {
          size_t idx = static_cast<size_t>(i) * w + j;
          double abs_err = std::fabs(static_cast<double>(h_out[idx]) -
                                     static_cast<double>(h_ref_top[idx]));
          double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref_top[idx])));
          double rel_err = abs_err / denom;
          if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
          if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
          if (abs_err > tol) ++vs.mismatch_count;
          ++vs.checked_elements;
        }
      }
      if (band < h) {
        std::vector<float> h_ref_bot(static_cast<size_t>(band) * w, 0.0f);
        const int bot_start = h - band;
        Stencil(h_in.data() + static_cast<size_t>(bot_start) * w,
                h_ref_bot.data(), band, w);
        for (int r = 1; r < band; ++r) {
          for (int j = 0; j < w; ++j) {
            size_t ref_idx = static_cast<size_t>(r) * w + j;
            size_t out_idx = static_cast<size_t>(bot_start + r) * w + j;
            double abs_err = std::fabs(static_cast<double>(h_out[out_idx]) -
                                       static_cast<double>(h_ref_bot[ref_idx]));
            double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref_bot[ref_idx])));
            double rel_err = abs_err / denom;
            if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
            if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
            if (abs_err > tol) ++vs.mismatch_count;
            ++vs.checked_elements;
          }
        }
      }
      vs.mode = "sampled";
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "cw12_stencil";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "H=" + std::to_string(h) + ",W=" + std::to_string(w);
  rec.denom_type = "cell";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 5.0 * static_cast<double>(total);
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "2D 5-point FP32 Jacobi stencil; coalesced grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
