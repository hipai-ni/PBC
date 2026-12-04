// ============================================================================
// File: cw24_batchnorm.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 24_BatchNorm (FP32):
//         inv = 1.0f / sqrtf(var + eps)
//         y[i] = gamma * (x[i] - mean) * inv + beta
//     Links directly against app/case_world/24_BatchNorm/cw24_BatchNorm.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void BatchNorm(const float* x, float* y, int n, float mean, float var,
               float gamma, float beta, float eps);
}

__global__ void cw24_batchnorm_scalar_kernel(const float* __restrict__ x,
                                             float* __restrict__ y, int n,
                                             float mean, float var, float gamma,
                                             float beta, float eps,
                                             uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  float inv = 1.0f / sqrtf(var + eps);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    y[i] = gamma * (x[i] - mean) * inv + beta;
  }
}

__global__ void cw24_batchnorm_vec4_kernel(const float4* __restrict__ x4,
                                           float4* __restrict__ y4, int n4,
                                           float mean, float var, float gamma,
                                           float beta, float eps,
                                           uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  float inv = 1.0f / sqrtf(var + eps);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    float4 a = x4[i];
    float4 out;
    out.x = gamma * (a.x - mean) * inv + beta;
    out.y = gamma * (a.y - mean) * inv + beta;
    out.z = gamma * (a.z - mean) * inv + beta;
    out.w = gamma * (a.w - mean) * inv + beta;
    y4[i] = out;
  }
}

static constexpr int SMEM_N = 4096;
static constexpr int SMEM_THREADS = 1024;
static constexpr int SMEM_REPS = 128;

__global__ void cw24_batchnorm_smem_kernel(const float* __restrict__ x,
                                           float* __restrict__ y, float mean,
                                           float var, float gamma, float beta,
                                           float eps, int reps,
                                           uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_x[SMEM_N];
  alignas(16) __shared__ float s_y[SMEM_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < SMEM_N; i += bdim) s_x[i] = x[i];
  __syncthreads();

  const float inv = rsqrtf(var + eps);
  const float scale = gamma * inv;
  const float base_bias = beta - mean * scale;

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_x4 = reinterpret_cast<const float4*>(s_x);
  float4* __restrict__ s_y4 = reinterpret_cast<float4*>(s_y);
  constexpr int SMEM_N4 = SMEM_N >> 2;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float delta = static_cast<float>(reps - 1 - r) * 1e-4f;
    const float bias = fmaf(delta, scale, base_bias);
    for (int i = tid; i < SMEM_N4; i += bdim) {
      float4 v = s_x4[i];
      float4 o = {fmaf(v.x, scale, bias), fmaf(v.y, scale, bias),
                  fmaf(v.z, scale, bias), fmaf(v.w, scale, bias)};
      s_y4[i] = o;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_N; i += bdim) y[i] = s_y[i];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw24_batchnorm (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int n = SMEM_N;
    const float mean = 1.25f, var = 3.99f, eps = 0.01f, gamma = 1.5f, beta = -0.75f;
    std::vector<float> h_x(n), h_y(n, 0.0f);
    for (int i = 0; i < n; ++i) h_x[i] = static_cast<float>((i % 65) - 32) * 0.5f;

    float *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw24_batchnorm_smem_kernel<<<1, SMEM_THREADS>>>(
          d_x, d_y, mean, var, gamma, beta, eps, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n);
    if (cli.verify) {
      std::vector<float> h_ref(n, 0.0f);
      BatchNorm(h_x.data(), h_ref.data(), n, mean, var, gamma, beta, eps);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(n);
      for (int i = 0; i < n; ++i) {
        double abs_err = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (abs_err > 1e-4) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_items = static_cast<uint64_t>(n) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw24_batchnorm";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "item";
    rec.denom_count = total_items;
    rec.flops = 4.0 * static_cast<double>(total_items);
    rec.bytes_moved = 2.0 * static_cast<double>(bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident FP32 BatchNorm (32 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 32;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 elements (1 MB in + 1 MB out) on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 24;  // 16,777,216 elements (64 MB in + 64 MB out)
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const float mean = 1.25f;
  const float var = 3.99f;
  const float eps = 0.01f;
  const float gamma = 1.5f;
  const float beta = -0.75f;

  std::vector<float> h_x(n), h_y(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    h_x[i] = static_cast<float>((i % 65) - 32) * 0.5f;
  }

  float *d_x = nullptr, *d_y = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
  });

  const bool use_vec4 = (n >= 4 && (n % 4 == 0));
  const int work_items = use_vec4 ? (n / 4) : n;
  const int threads = (work_items < 256) ? ((work_items + 31) / 32 * 32) : 256;
  int blocks = (work_items + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    if (use_vec4) {
      cw24_batchnorm_vec4_kernel<<<blocks, threads>>>(
          reinterpret_cast<const float4*>(d_x), reinterpret_cast<float4*>(d_y),
          n / 4, mean, var, gamma, beta, eps, sm_hits);
    } else {
      cw24_batchnorm_scalar_kernel<<<blocks, threads>>>(
          d_x, d_y, n, mean, var, gamma, beta, eps, sm_hits);
    }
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    const int check_n = (n < 65536) ? n : 65536;
    std::vector<float> h_ref(check_n, 0.0f);
    BatchNorm(h_x.data(), h_ref.data(), check_n, mean, var, gamma, beta, eps);

    vs.mode = (check_n == n) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_n);
    vs.mismatch_count = 0;
    for (int i = 0; i < check_n; ++i) {
      double abs_err = std::fabs(static_cast<double>(h_y[i]) -
                                 static_cast<double>(h_ref[i]));
      double rel_err = abs_err / (std::fabs(static_cast<double>(h_ref[i])) + 1e-12);
      if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
      if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
      if (abs_err > 1e-4) {
        ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "cw24_batchnorm";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n);
  rec.denom_type = "item";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = 4.0 * static_cast<double>(n);
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = use_vec4 ? "float4 vectorized grid-stride; FP32 BatchNorm"
                       : "scalar grid-stride; FP32 BatchNorm";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
