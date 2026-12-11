// ============================================================================
// File: ts062_s255.cu
// Description:
//     GPU benchmark for TSVC ts062_s255 (2-level carry-around scalar expansion):
//       a[0] = (b[0] + b[n-1] + b[n-2]) * 0.333f
//       a[1] = (b[1] + b[0]   + b[n-1]) * 0.333f
//       a[i] = (b[i] + b[i-1] + b[i-2]) * 0.333f  (i >= 2)
//     Links against ref_c/tsvc/ts062_s255.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts062_s255_fp32(float* a, float* b, int n);
}

namespace {

constexpr int SMEM_MAX_N = 4096;
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void ts062_s255_full_kernel(float* __restrict__ a,
                                       const float* __restrict__ b, int n,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    float bi = b[i];
    float x = (i == 0) ? b[n - 1] : b[i - 1];
    float y = (i == 0) ? b[n - 2] : ((i == 1) ? b[n - 1] : b[i - 2]);
    a[i] = (bi + x + y) * 0.333f;
  }
}

__global__ void ts062_s255_smem_kernel(float* __restrict__ a,
                                       const float* __restrict__ b, int n,
                                       int reps, uint64_t* __restrict__ d_cyc) {
  // Leading 2-element wrap-around halo eliminates all boundary branches.
  alignas(16) __shared__ float s_b[SMEM_MAX_N + 4];
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_b[i + 2] = b[i];
  }
  if (tid == 0) {
    s_b[0] = b[n - 2];
    s_b[1] = b[n - 1];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int n4 = n >> 2;
  float4* __restrict__ s_a4 = reinterpret_cast<float4*>(s_a);
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float scale = 0.333f + static_cast<float>(reps - 1 - r) * 1e-4f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
      int base = i4 << 2;
      float b0 = s_b[base + 0];
      float b1 = s_b[base + 1];
      float b2 = s_b[base + 2];
      float b3 = s_b[base + 3];
      float b4 = s_b[base + 4];
      float b5 = s_b[base + 5];
      s_a4[i4] = make_float4((b2 + b1 + b0) * scale, (b3 + b2 + b1) * scale,
                             (b4 + b3 + b2) * scale, (b5 + b4 + b3) * scale);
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
    std::fprintf(stderr, "Unsupported --impl %s for ts062_s255\n",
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
  int blocks = is_smem ? 1 : ((n + threads - 1) / threads);
  if (!is_smem && blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (!is_smem && cli.grid_cap > 0 && blocks > cli.grid_cap) blocks = cli.grid_cap;

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    auto launch = [&]() {
      ts062_s255_smem_kernel<<<1, threads>>>(d_a, d_b, n, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    ts062_s255_full_kernel<<<blocks, threads>>>(d_a, d_b, n, probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      ts062_s255_full_kernel<<<blocks, threads>>>(d_a, d_b, n, nullptr);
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
    ts062_s255_fp32(ref_a.data(), h_b.data(), n);
    vs = tsvc_verify_fp32(h_out.data(), ref_a.data(), n, 1e-5, 1e-5);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts062_s255";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_smem ? ("N=" + std::to_string(n) + ",reps=" + std::to_string(SMEM_REPS))
                           : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = is_smem ? (static_cast<uint64_t>(n) * SMEM_REPS)
                            : static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(rec.denom_count) * 3.0;
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 2.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? "smem scalar-expanded 3-tap halo + float4 store"
                      : "full scalar-expanded parallel stencil";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  return vs.passed ? 0 : 1;
}
