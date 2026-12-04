// ============================================================================
// File: app/gpu/aihot_fp32/ah04_swiglu.cu
// Description:
//     CUDA benchmark for AH04 SwiGLU (FP32): y[i] = silu(a[i]) * b[i].
//     Links directly against app/aihot_fp32/ah04_swiglu/ah04_swiglu.c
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
void swiglu_fp32(const float* a, const float* b, float* y, int n);
}

namespace {

__device__ __forceinline__ float silu_op(float x) {
  float e = __expf(-fabsf(x));
  float denom = 1.0f + e;
  return (x >= 0.0f) ? __fdividef(x, denom) : __fdividef(x * e, denom);
}

__global__ void swiglu_fp32_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ y, int n,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* y4 = reinterpret_cast<float4*>(y);
    for (int i = tid; i < n4; i += stride) {
      float4 va = a4[i];
      float4 vb = b4[i];
      float4 vy;
      vy.x = silu_op(va.x) * vb.x;
      vy.y = silu_op(va.y) * vb.y;
      vy.z = silu_op(va.z) * vb.z;
      vy.w = silu_op(va.w) * vb.w;
      y4[i] = vy;
    }
  } else {
    for (int i = tid; i < n; i += stride) {
      y[i] = silu_op(a[i]) * b[i];
    }
  }
}

constexpr int SMEM_MAX_N = 3072;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void swiglu_fp32_smem_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ y, int n, int reps,
                                        uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  alignas(16) __shared__ float s_y[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_a[i] = a[i];
    s_b[i] = b[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const float4* __restrict__ s_a4 = reinterpret_cast<const float4*>(s_a);
    const float4* __restrict__ s_b4 = reinterpret_cast<const float4*>(s_b);
    float4* __restrict__ s_y4 = reinterpret_cast<float4*>(s_y);
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      float delta = static_cast<float>(reps - 1 - r) * 1e-4f;
      for (int i = tid; i < n4; i += bdim) {
        float4 va = s_a4[i];
        float4 vb = s_b4[i];
        float4 vy;
        vy.x = silu_op(va.x + delta) * vb.x;
        vy.y = silu_op(va.y + delta) * vb.y;
        vy.z = silu_op(va.z + delta) * vb.z;
        vy.w = silu_op(va.w + delta) * vb.w;
        s_y4[i] = vy;
      }
      asm volatile("" ::: "memory");
    }
  } else {
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      float delta = static_cast<float>(reps - 1 - r) * 1e-4f;
      for (int i = tid; i < n; i += bdim) {
        s_y[i] = silu_op(s_a[i] + delta) * s_b[i];
      }
      asm volatile("" ::: "memory");
    }
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    y[i] = s_y[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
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
    std::fprintf(stderr, "Unsupported --impl %s for ah04_swiglu\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "smem") {
    n = SMEM_MAX_N;
    default_grid_cap = 1;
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
  const bool is_smem = (cli.tier == "smem" && cli.impl == "cuda_core");
  if (is_smem && n > SMEM_MAX_N) {
    std::fprintf(stderr, "--n %d exceeds SMEM_MAX_N (%d) for --tier smem\n", n,
                 SMEM_MAX_N);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<float> h_a(n), h_b(n), h_y(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    h_a[i] = static_cast<float>((i % 41) - 20) * 0.25f;
    h_b[i] = static_cast<float>((i % 23) - 11) * 0.125f;
  }

  float *d_a = nullptr, *d_b = nullptr, *d_y = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int default_threads = is_smem ? SMEM_THREADS : ((n <= 64) ? 64 : 256);
  const int threads = (cli.block_size > 0) ? cli.block_size : default_threads;
  const int work_items = ((n & 3) == 0) ? (n >> 2) : n;
  int blocks = is_smem ? 1 : ((work_items + threads - 1) / threads);
  if (!is_smem) {
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
  }

  int active_sms = 1;
  double smem_hw_cycles = 0.0;
  TimingStats timing;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    auto launch_smem = [&]() {
      swiglu_fp32_smem_kernel<<<1, threads>>>(d_a, d_b, d_y, n, SMEM_REPS,
                                              d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) {
      launch_smem();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_samples;
    std::vector<double> cyc_samples;
    us_samples.reserve(runs);
    cyc_samples.reserve(runs);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int it = 0; it < runs; ++it) {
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
    CUDA_CHECK(cudaFree(d_cyc));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    size_t mid = us_samples.size() / 2;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = (us_samples.size() % 2 == 1)
                           ? us_samples[mid]
                           : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];

    smem_hw_cycles = (cyc_samples.size() % 2 == 1)
                         ? cyc_samples[mid]
                         : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);
    active_sms = 1;
  } else {
    auto launch = [&](uint32_t* sm_hits) {
      swiglu_fp32_kernel<<<blocks, threads>>>(d_a, d_b, d_y, n, sm_hits);
      CUDA_CHECK(cudaGetLastError());
    };

    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();

    timing =
        measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<float> h_ref(n, 0.0f);
    swiglu_fp32(h_a.data(), h_b.data(), h_ref.data(), n);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    for (int i = 0; i < n; ++i) {
      double diff = std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]));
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

  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "ah04_swiglu";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = is_smem
                       ? ("N=" + std::to_string(n) + ",reps=" +
                          std::to_string(SMEM_REPS))
                       : ("N=" + std::to_string(n));
  rec.denom_type = "output";
  rec.denom_count = is_smem
                        ? (static_cast<uint64_t>(SMEM_REPS) *
                           static_cast<uint64_t>(n))
                        : static_cast<uint64_t>(n);
  rec.flops = 5.0 * static_cast<double>(rec.denom_count);
  rec.bytes_moved = is_smem
                        ? (3.0 * static_cast<double>(SMEM_REPS) *
                           static_cast<double>(bytes))
                        : (3.0 * static_cast<double>(bytes));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem
                  ? "in-SMEM/LDS pure compute (grid=1, block=512, 64 reps, clock64)"
                  : "float4 vectorized FP32 SwiGLU (CUDA Core + SFU expf)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
