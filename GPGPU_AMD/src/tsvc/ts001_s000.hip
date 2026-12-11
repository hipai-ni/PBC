// ============================================================================
// File: ts001_s000.cu
// Description:
//     GPU benchmark for TSVC ts001_s000: a[i] = b[i] + 1.0f
//     Links against ref_c/tsvc/ts001_s000.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts001_s000_fp32(float* a, float* b, int n);
}

namespace {

constexpr int SMEM_MAX_N = 4096;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void ts001_s000_full_vec4_kernel(float4* __restrict__ a4,
                                            const float4* __restrict__ b4,
                                            int n4, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    float4 b = b4[i];
    a4[i] = make_float4(b.x + 1.0f, b.y + 1.0f, b.z + 1.0f, b.w + 1.0f);
  }
}

__global__ void ts001_s000_smem_kernel(float* __restrict__ a,
                                       const float* __restrict__ b, int n,
                                       int reps, uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_b[i] = b[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int n4 = n >> 2;
  const float4* __restrict__ s_b4 = reinterpret_cast<const float4*>(s_b);
  float4* __restrict__ s_a4 = reinterpret_cast<float4*>(s_a);
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float c = 1.0f + static_cast<float>(reps - 1 - r) * 0.25f;
    for (int i = tid; i < n4; i += bdim) {
      float4 v = s_b4[i];
      s_a4[i] = make_float4(v.x + c, v.y + c, v.z + c, v.w + c);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    a[i] = s_a[i];
  }
}

}  // namespace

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
    std::fprintf(stderr, "Unsupported --impl %s for ts001_s000\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");
  int n = is_smem ? SMEM_MAX_N : (1 << 24);
  if (n_override > 0) n = n_override;
  n = (n / 4) * 4;
  if (n < 4) n = 4;
  if (is_smem && n > SMEM_MAX_N) n = SMEM_MAX_N;

  std::vector<float> h_a(n, 0.0f), h_b(n);
  tsvc_init_1d(h_a, 1, 1);
  tsvc_init_1d(h_b, 2, 2);

  float *d_a = nullptr, *d_b = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads =
      (cli.block_size > 0) ? cli.block_size : (is_smem ? SMEM_THREADS : 256);
  int blocks = is_smem ? 1 : ((n / 4 + threads - 1) / threads);
  if (!is_smem && blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (!is_smem && cli.grid_cap > 0 && blocks > cli.grid_cap) blocks = cli.grid_cap;

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    auto launch = [&]() {
      ts001_s000_smem_kernel<<<1, threads>>>(d_a, d_b, n, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    ts001_s000_full_vec4_kernel<<<blocks, threads>>>(
        reinterpret_cast<float4*>(d_a), reinterpret_cast<const float4*>(d_b),
        n / 4, probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      ts001_s000_full_vec4_kernel<<<blocks, threads>>>(
          reinterpret_cast<float4*>(d_a), reinterpret_cast<const float4*>(d_b),
          n / 4, nullptr);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = measure_kernel_us(launch, cli.warmup, cli.iters);
  }

  std::vector<float> h_out(n, 0.0f);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    std::vector<float> ref_a = h_a;
    ts001_s000_fp32(ref_a.data(), h_b.data(), n);
    vs = tsvc_verify_fp32(h_out.data(), ref_a.data(), n, 1e-5, 1e-5);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts001_s000";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_smem ? ("N=" + std::to_string(n) + ",reps=" + std::to_string(SMEM_REPS))
                           : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = is_smem ? (static_cast<uint64_t>(n) * SMEM_REPS)
                            : static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(rec.denom_count);
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 2.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? "smem float4 128-bit LDS/STS" : "full float4 grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  return vs.passed ? 0 : 1;
}
