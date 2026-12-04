// ============================================================================
// File: app/gpu/aihot_fp32/ah22_gaussian.cu
// Description:
//     CUDA benchmark for AH22 Box-Muller Gaussian RNG (FP32):
//       out[i] = sqrt(-2 * log(max(u1, min_uniform))) * cos(2 * pi * u2)
//     Links directly against app/aihot_fp32/ah22_gaussian/ah22_gaussian.c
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
void gaussian_fp32(float* out, int n, uint32_t seed, float min_uniform);
}

namespace {

__device__ __forceinline__ uint32_t lcg_dev(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

__device__ __forceinline__ float uniform01_dev(uint32_t& s) {
  return static_cast<float>(lcg_dev(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void gaussian_fp32_kernel(float* __restrict__ out, int n,
                                     uint32_t seed, float min_uniform,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  for (int i = tid; i < n; i += stride) {
    uint32_t st = seed + static_cast<uint32_t>(i) * 747796405u + 2891336453u;
    float u1 = uniform01_dev(st);
    float u2 = uniform01_dev(st);
    u1 = fmaxf(u1, min_uniform);
    out[i] = sqrtf(-2.0f * __logf(u1)) * __cosf(2.0f * 3.14159265f * u2);
  }
}

constexpr int SMEM_N = 4096;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void gaussian_fp32_smem_kernel(float* __restrict__ out,
                                          uint32_t seed, float min_uniform,
                                          int reps,
                                          uint64_t* __restrict__ d_cyc) {
  __shared__ float s_out[SMEM_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const uint32_t rep_seed = seed + static_cast<uint32_t>(reps - 1 - rep);
    for (int i = tid; i < SMEM_N; i += bdim) {
      uint32_t st = rep_seed + static_cast<uint32_t>(i) * 747796405u + 2891336453u;
      float u1 = uniform01_dev(st);
      float u2 = uniform01_dev(st);
      u1 = fmaxf(u1, min_uniform);
      s_out[i] = sqrtf(-2.0f * __logf(u1)) * __cosf(2.0f * 3.14159265f * u2);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_N; i += bdim) {
    out[i] = s_out[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  const uint32_t seed = 12345u;
  const float min_uniform = 1e-7f;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah22_gaussian\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t bytes = static_cast<size_t>(SMEM_N) * sizeof(float);
    std::vector<float> h_out(SMEM_N, 0.0f);

    float* d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch = [&]() {
      gaussian_fp32_smem_kernel<<<1, smem_threads>>>(d_out, seed, min_uniform,
                                                     SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = 0.0;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = SMEM_N;
    if (cli.verify) {
      const double tol_abs = 1e-5;
      const double tol_rel = 1e-5;
      std::vector<float> h_ref(SMEM_N, 0.0f);
      gaussian_fp32(h_ref.data(), SMEM_N, seed, min_uniform);
      vs.mode = "full";
      vs.checked_elements = SMEM_N;
      for (int i = 0; i < SMEM_N; ++i) {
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

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah22_gaussian";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(SMEM_N) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_N) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 8.0 * static_cast<double>(SMEM_N) * static_cast<double>(SMEM_REPS);
    rec.bytes_moved = static_cast<double>(bytes) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident Box-Muller FP32 Gaussian RNG (clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "sm1") {
    n = 262144;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16777216;
  } else if (cli.tier == "custom") {
    n = 1048576;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  std::vector<float> h_out(n, 0.0f);

  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  const int threads = (n <= 64) ? 64 : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    gaussian_fp32_kernel<<<blocks, threads>>>(d_out, n, seed, min_uniform,
                                              sm_hits);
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
  timing.h2d_us = 0.0;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    const int check_n = (n <= 262144) ? n : 65536;
    std::vector<float> h_ref(check_n, 0.0f);
    gaussian_fp32(h_ref.data(), check_n, seed, min_uniform);
    vs.mode = (check_n == n) ? "full" : "prefix_64k";
    vs.checked_elements = static_cast<size_t>(check_n);
    for (int i = 0; i < check_n; ++i) {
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

  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah22_gaussian";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = 8.0 * static_cast<double>(n);
  rec.bytes_moved = static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Box-Muller FP32 Gaussian RNG (CUDA Core + SFU log/sqrt/cos)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
