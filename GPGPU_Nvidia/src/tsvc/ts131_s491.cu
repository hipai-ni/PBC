// ============================================================================
// File: ts131_s491.cu
// Description:
//     GPU benchmark for TSVC ts131_s491 (indirect scatter):
//       a[ip[i]] = b[i] + c[i] * d[i], with ip[i] = (i * 7 + 3) % n
//     For power-of-2 n, gcd(7, n) == 1 so ip is a bijection (conflict-free).
//     Links against ref_c/tsvc/ts131_s491.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts131_s491_fp32(float* a, float* b, float* c, float* d, const int* ip,
                      int n);
}

namespace {

constexpr int SMEM_MAX_N = 2048;  // 5 arrays * 8KB = 40KB SMEM
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void ts131_s491_full_kernel(float* __restrict__ a,
                                       const float* __restrict__ b,
                                       const float* __restrict__ c,
                                       const float* __restrict__ d,
                                       const int* __restrict__ ip, int n,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    a[ip[i]] = fmaf(c[i], d[i], b[i]);
  }
}

__global__ void ts131_s491_smem_kernel(float* __restrict__ a,
                                       const float* __restrict__ b,
                                       const float* __restrict__ c,
                                       const float* __restrict__ d,
                                       const int* __restrict__ ip, int n,
                                       int reps,
                                       uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  alignas(16) __shared__ float s_c[SMEM_MAX_N];
  alignas(16) __shared__ float s_d[SMEM_MAX_N];
  alignas(16) __shared__ int s_ip[SMEM_MAX_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_b[i] = b[i];
    s_c[i] = c[i];
    s_d[i] = d[i];
    s_ip[i] = ip[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    for (int i = tid; i < n; i += bdim) {
      s_a[s_ip[i]] = fmaf(s_c[i], s_d[i], s_b[i] + p);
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
    std::fprintf(stderr, "Unsupported --impl %s for ts131_s491\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");
  int n = is_smem ? SMEM_MAX_N : (1 << 22);
  if (n_override > 0) n = n_override;
  if (is_smem && n > SMEM_MAX_N) n = SMEM_MAX_N;

  std::vector<float> h_a(n, 0.0f), h_b(n), h_c(n), h_d(n);
  std::vector<int> h_ip(n);
  tsvc_init_1d(h_a, 1, 1);
  tsvc_init_1d(h_b, 2, 2);
  tsvc_init_1d(h_c, 3, 3);
  tsvc_init_1d(h_d, 4, 4);
  for (int i = 0; i < n; ++i) {
    h_ip[i] = static_cast<int>((static_cast<uint64_t>(i) * 7ull + 3ull) %
                               static_cast<uint64_t>(n));
  }

  float *d_a, *d_b, *d_c, *d_d;
  int* d_ip;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  const size_t ibytes = static_cast<size_t>(n) * sizeof(int);
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMalloc(&d_d, bytes));
  CUDA_CHECK(cudaMalloc(&d_ip, ibytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d, h_d.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ip, h_ip.data(), ibytes, cudaMemcpyHostToDevice));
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
      ts131_s491_smem_kernel<<<1, threads>>>(d_a, d_b, d_c, d_d, d_ip, n,
                                             SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    ts131_s491_full_kernel<<<blocks, threads>>>(d_a, d_b, d_c, d_d, d_ip, n,
                                                probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      ts131_s491_full_kernel<<<blocks, threads>>>(d_a, d_b, d_c, d_d, d_ip, n,
                                                  nullptr);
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
    ts131_s491_fp32(ref_a.data(), h_b.data(), h_c.data(), h_d.data(),
                    h_ip.data(), n);
    vs = tsvc_verify_fp32(h_out.data(), ref_a.data(), n, 1e-4, 1e-4);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts131_s491";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_smem ? ("N=" + std::to_string(n) + ",reps=" + std::to_string(SMEM_REPS))
                           : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = is_smem ? (static_cast<uint64_t>(n) * SMEM_REPS)
                            : static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(rec.denom_count) * 2.0;
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 5.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? "smem indirect scatter (bijective ip)"
                      : "full indirect scatter (bijective ip)";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_d));
  CUDA_CHECK(cudaFree(d_ip));
  return vs.passed ? 0 : 1;
}
