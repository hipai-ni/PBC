// ============================================================================
// File: ts076_s279.cu
// Description:
//     GPU benchmark for TSVC ts076_s279 (control flow: vector if/gotos).
//     Links against ref_c/tsvc/ts076_s279.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts076_s279_fp32(float* a, float* b, float* c, float* d, float* e, int n);
}

namespace {

constexpr int SMEM_MAX_N = 1024;  // 8 arrays * 4KB = 32KB SMEM
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__device__ __forceinline__ void s279_step(float& ai, float& bi, float& ci,
                                          float di, float ei) {
  if (ai > 0.0f) {
    ci = -ci + ei * ei;
  } else {
    bi = -bi + di * di;
    if (bi > ai) {
      ci += di * ei;
    }
  }
  ai = bi + ci * di;
}

__global__ void ts076_s279_full_kernel(
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ c_in, const float* __restrict__ d,
    const float* __restrict__ e, float* __restrict__ a_out,
    float* __restrict__ b_out, float* __restrict__ c_out, int n,
    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    float ai = a_in[i];
    float bi = b_in[i];
    float ci = c_in[i];
    s279_step(ai, bi, ci, d[i], e[i]);
    a_out[i] = ai;
    b_out[i] = bi;
    c_out[i] = ci;
  }
}

__global__ void ts076_s279_smem_kernel(
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ c_in, const float* __restrict__ d,
    const float* __restrict__ e, float* __restrict__ a_out,
    float* __restrict__ b_out, float* __restrict__ c_out, int n, int reps,
    uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_a0[SMEM_MAX_N];
  alignas(16) __shared__ float s_b0[SMEM_MAX_N];
  alignas(16) __shared__ float s_c0[SMEM_MAX_N];
  alignas(16) __shared__ float s_d[SMEM_MAX_N];
  alignas(16) __shared__ float s_e[SMEM_MAX_N];
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  alignas(16) __shared__ float s_c[SMEM_MAX_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_a0[i] = a_in[i];
    s_b0[i] = b_in[i];
    s_c0[i] = c_in[i];
    s_d[i] = d[i];
    s_e[i] = e[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    for (int i = tid; i < n; i += bdim) {
      float ai = s_a0[i];
      float bi = s_b0[i] + p;
      float ci = s_c0[i];
      s279_step(ai, bi, ci, s_d[i], s_e[i]);
      s_a[i] = ai;
      s_b[i] = bi;
      s_c[i] = ci;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    a_out[i] = s_a[i];
    b_out[i] = s_b[i];
    c_out[i] = s_c[i];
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
    std::fprintf(stderr, "Unsupported --impl %s for ts076_s279\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");
  int n = is_smem ? SMEM_MAX_N : (1 << 22);
  if (n_override > 0) n = n_override;
  if (is_smem && n > SMEM_MAX_N) n = SMEM_MAX_N;

  std::vector<float> h_a(n), h_b(n), h_c(n), h_d(n), h_e(n);
  tsvc_init_1d(h_a, 1, 1);
  tsvc_init_1d(h_b, 2, 2);
  tsvc_init_1d(h_c, 3, 3);
  tsvc_init_1d(h_d, 4, 4);
  tsvc_init_1d(h_e, 5, 5);

  float *d_a0, *d_b0, *d_c0, *d_d, *d_e, *d_a, *d_b, *d_c;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_a0, bytes));
  CUDA_CHECK(cudaMalloc(&d_b0, bytes));
  CUDA_CHECK(cudaMalloc(&d_c0, bytes));
  CUDA_CHECK(cudaMalloc(&d_d, bytes));
  CUDA_CHECK(cudaMalloc(&d_e, bytes));
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_a0, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b0, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c0, h_c.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d, h_d.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e, h_e.data(), bytes, cudaMemcpyHostToDevice));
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
      ts076_s279_smem_kernel<<<1, threads>>>(d_a0, d_b0, d_c0, d_d, d_e, d_a,
                                             d_b, d_c, n, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    ts076_s279_full_kernel<<<blocks, threads>>>(d_a0, d_b0, d_c0, d_d, d_e, d_a,
                                                d_b, d_c, n, probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      ts076_s279_full_kernel<<<blocks, threads>>>(d_a0, d_b0, d_c0, d_d, d_e,
                                                  d_a, d_b, d_c, n, nullptr);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = measure_kernel_us(launch, cli.warmup, cli.iters);
  }

  std::vector<float> out_a(n), out_b(n), out_c(n);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(out_a.data(), d_a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_b.data(), d_b, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    std::vector<float> ref_a = h_a, ref_b = h_b, ref_c = h_c;
    ts076_s279_fp32(ref_a.data(), ref_b.data(), ref_c.data(), h_d.data(),
                    h_e.data(), n);
    VerifyStats va = tsvc_verify_fp32(out_a.data(), ref_a.data(), n, 1e-4, 1e-4);
    VerifyStats vb = tsvc_verify_fp32(out_b.data(), ref_b.data(), n, 1e-4, 1e-4);
    VerifyStats vc = tsvc_verify_fp32(out_c.data(), ref_c.data(), n, 1e-4, 1e-4);
    vs.mode = "fp32_tol";
    vs.total_elements = va.total_elements + vb.total_elements + vc.total_elements;
    vs.checked_elements = vs.total_elements;
    vs.mismatch_count = va.mismatch_count + vb.mismatch_count + vc.mismatch_count;
    vs.max_abs_err = std::max({va.max_abs_err, vb.max_abs_err, vc.max_abs_err});
    vs.max_rel_err = std::max({va.max_rel_err, vb.max_rel_err, vc.max_rel_err});
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts076_s279";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_smem ? ("N=" + std::to_string(n) + ",reps=" + std::to_string(SMEM_REPS))
                           : ("N=" + std::to_string(n));
  rec.denom_type = "input";
  rec.denom_count = is_smem ? (static_cast<uint64_t>(n) * SMEM_REPS)
                            : static_cast<uint64_t>(n);
  rec.flops = static_cast<double>(rec.denom_count) * 5.0;
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 8.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? "smem multi-branch if/goto" : "full multi-branch grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a0));
  CUDA_CHECK(cudaFree(d_b0));
  CUDA_CHECK(cudaFree(d_c0));
  CUDA_CHECK(cudaFree(d_d));
  CUDA_CHECK(cudaFree(d_e));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  return vs.passed ? 0 : 1;
}
