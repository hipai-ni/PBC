// ============================================================================
// File: ts151_vbor.cu
// Description:
//     GPU benchmark for TSVC ts151_vbor (59 FLOPs for 6 loads + 1 store).
//     Links against ref_c/tsvc/ts151_vbor.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts151_vbor_fp32(float* a, float* b, float* c, float* d, float* e,
                      float* x, float* aa, int n, int m);
}

namespace {

constexpr int SMEM_MAX_M = 1024;  // 7 arrays * 4KB = 28KB SMEM
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__device__ __forceinline__ float vbor_eval(float a1, float b1, float c1,
                                           float d1, float e1, float f1) {
  float a2 = a1 * b1 * c1 + a1 * b1 * d1 + a1 * b1 * e1 + a1 * b1 * f1 +
             a1 * c1 * d1 + a1 * c1 * e1 + a1 * c1 * f1 + a1 * d1 * e1 +
             a1 * d1 * f1 + a1 * e1 * f1;
  float b2 = b1 * c1 * d1 + b1 * c1 * e1 + b1 * c1 * f1 + b1 * d1 * e1 +
             b1 * d1 * f1 + b1 * e1 * f1;
  float c2 = c1 * d1 * e1 + c1 * d1 * f1 + c1 * e1 * f1;
  float d2 = d1 * e1 * f1;
  return a2 * b2 * c2 * d2;
}

__global__ void ts151_vbor_full_vec4_kernel(
    const float4* __restrict__ a4, const float4* __restrict__ b4,
    const float4* __restrict__ c4, const float4* __restrict__ d4,
    const float4* __restrict__ e4, const float4* __restrict__ f4,
    float4* __restrict__ x4, int m4, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < m4; i += stride) {
    float4 va = a4[i], vb = b4[i], vc = c4[i], vd = d4[i], ve = e4[i], vf = f4[i];
    x4[i] = make_float4(vbor_eval(va.x, vb.x, vc.x, vd.x, ve.x, vf.x),
                        vbor_eval(va.y, vb.y, vc.y, vd.y, ve.y, vf.y),
                        vbor_eval(va.z, vb.z, vc.z, vd.z, ve.z, vf.z),
                        vbor_eval(va.w, vb.w, vc.w, vd.w, ve.w, vf.w));
  }
}

__global__ void ts151_vbor_smem_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c, const float* __restrict__ d,
    const float* __restrict__ e, const float* __restrict__ f,
    float* __restrict__ x, int m, int reps, uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_a[SMEM_MAX_M];
  alignas(16) __shared__ float s_b[SMEM_MAX_M];
  alignas(16) __shared__ float s_c[SMEM_MAX_M];
  alignas(16) __shared__ float s_d[SMEM_MAX_M];
  alignas(16) __shared__ float s_e[SMEM_MAX_M];
  alignas(16) __shared__ float s_f[SMEM_MAX_M];
  alignas(16) __shared__ float s_x[SMEM_MAX_M];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < m; i += bdim) {
    s_a[i] = a[i];
    s_b[i] = b[i];
    s_c[i] = c[i];
    s_d[i] = d[i];
    s_e[i] = e[i];
    s_f[i] = f[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int m4 = m >> 2;
  const float4* __restrict__ sa4 = reinterpret_cast<const float4*>(s_a);
  const float4* __restrict__ sb4 = reinterpret_cast<const float4*>(s_b);
  const float4* __restrict__ sc4 = reinterpret_cast<const float4*>(s_c);
  const float4* __restrict__ sd4 = reinterpret_cast<const float4*>(s_d);
  const float4* __restrict__ se4 = reinterpret_cast<const float4*>(s_e);
  const float4* __restrict__ sf4 = reinterpret_cast<const float4*>(s_f);
  float4* __restrict__ sx4 = reinterpret_cast<float4*>(s_x);

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    for (int i = tid; i < m4; i += bdim) {
      float4 va = sa4[i], vb = sb4[i], vc = sc4[i];
      float4 vd = sd4[i], ve = se4[i], vf = sf4[i];
      sx4[i] = make_float4(vbor_eval(va.x + p, vb.x, vc.x, vd.x, ve.x, vf.x),
                           vbor_eval(va.y + p, vb.y, vc.y, vd.y, ve.y, vf.y),
                           vbor_eval(va.z + p, vb.z, vc.z, vd.z, ve.z, vf.z),
                           vbor_eval(va.w + p, vb.w, vc.w, vd.w, ve.w, vf.w));
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < m; i += bdim) {
    x[i] = s_x[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int m_override = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if ((arg == "--m" || arg == "--n") && i + 1 < argc) {
      m_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ts151_vbor\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");
  int m = is_smem ? SMEM_MAX_M : (1 << 22);
  if (m_override > 0) m = m_override;
  m = (m / 4) * 4;
  if (m < 4) m = 4;
  if (is_smem && m > SMEM_MAX_M) m = SMEM_MAX_M;

  std::vector<float> h_a(m), h_b(m), h_c(m), h_d(m), h_e(m), h_f(m), h_x(m, 0.0f);
  tsvc_init_1d(h_a, 1, 1);
  tsvc_init_1d(h_b, 2, 2);
  tsvc_init_1d(h_c, 3, 3);
  tsvc_init_1d(h_d, 4, 4);
  tsvc_init_1d(h_e, 5, 5);
  tsvc_init_2d(h_f, 7, 3);

  float *d_a, *d_b, *d_c, *d_d, *d_e, *d_f, *d_x;
  const size_t bytes = static_cast<size_t>(m) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMalloc(&d_d, bytes));
  CUDA_CHECK(cudaMalloc(&d_e, bytes));
  CUDA_CHECK(cudaMalloc(&d_f, bytes));
  CUDA_CHECK(cudaMalloc(&d_x, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d, h_d.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e, h_e.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f, h_f.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads =
      (cli.block_size > 0) ? cli.block_size : (is_smem ? SMEM_THREADS : 256);
  int blocks = is_smem ? 1 : ((m / 4 + threads - 1) / threads);
  if (!is_smem && blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (!is_smem && cli.grid_cap > 0 && blocks > cli.grid_cap) blocks = cli.grid_cap;

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    auto launch = [&]() {
      ts151_vbor_smem_kernel<<<1, threads>>>(d_a, d_b, d_c, d_d, d_e, d_f, d_x,
                                             m, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    ts151_vbor_full_vec4_kernel<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(d_a), reinterpret_cast<const float4*>(d_b),
        reinterpret_cast<const float4*>(d_c), reinterpret_cast<const float4*>(d_d),
        reinterpret_cast<const float4*>(d_e), reinterpret_cast<const float4*>(d_f),
        reinterpret_cast<float4*>(d_x), m / 4, probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      ts151_vbor_full_vec4_kernel<<<blocks, threads>>>(
          reinterpret_cast<const float4*>(d_a), reinterpret_cast<const float4*>(d_b),
          reinterpret_cast<const float4*>(d_c), reinterpret_cast<const float4*>(d_d),
          reinterpret_cast<const float4*>(d_e), reinterpret_cast<const float4*>(d_f),
          reinterpret_cast<float4*>(d_x), m / 4, nullptr);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = measure_kernel_us(launch, cli.warmup, cli.iters);
  }

  std::vector<float> h_out(m, 0.0f);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    std::vector<float> ref_x(m, 0.0f);
    ts151_vbor_fp32(h_a.data(), h_b.data(), h_c.data(), h_d.data(), h_e.data(),
                    ref_x.data(), h_f.data(), m, m);
    vs = tsvc_verify_fp32(h_out.data(), ref_x.data(), m, 1e-3, 1e-4);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts151_vbor";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_smem ? ("M=" + std::to_string(m) + ",reps=" + std::to_string(SMEM_REPS))
                           : ("M=" + std::to_string(m));
  rec.denom_type = "input";
  rec.denom_count = is_smem ? (static_cast<uint64_t>(m) * SMEM_REPS)
                            : static_cast<uint64_t>(m);
  rec.flops = static_cast<double>(rec.denom_count) * 59.0;
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 7.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? "smem float4 59-flop arithmetic dense" : "full float4 grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_d));
  CUDA_CHECK(cudaFree(d_e));
  CUDA_CHECK(cudaFree(d_f));
  CUDA_CHECK(cudaFree(d_x));
  return vs.passed ? 0 : 1;
}
