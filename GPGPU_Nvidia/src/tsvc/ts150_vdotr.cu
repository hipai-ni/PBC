// ============================================================================
// File: ts150_vdotr.cu
// Description:
//     GPU benchmark for TSVC ts150_vdotr: dot = sum(a[i] * b[i]).
//     Links against ref_c/tsvc/ts150_vdotr.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts150_vdotr_fp32(float* a, float* b, int n);
}

namespace {

constexpr int SMEM_MAX_N = 4096;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void ts150_vdotr_full_kernel(const float4* __restrict__ a4,
                                        const float4* __restrict__ b4, int n4,
                                        float* __restrict__ d_out,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float s_warp[32];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  const int stride = blockDim.x * gridDim.x;

  float acc = 0.0f;
  for (int i = idx; i < n4; i += stride) {
    float4 va = a4[i];
    float4 vb = b4[i];
    acc = fmaf(va.x, vb.x, acc);
    acc = fmaf(va.y, vb.y, acc);
    acc = fmaf(va.z, vb.z, acc);
    acc = fmaf(va.w, vb.w, acc);
  }

  acc = tsvc_warp_sum(acc);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) s_warp[warp] = acc;
  __syncthreads();

  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
    v = tsvc_warp_sum(v);
    if (lane == 0) atomicAdd(d_out, v);
  }
}

__global__ void ts150_vdotr_smem_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b, int n,
                                        int reps, float* __restrict__ d_out,
                                        uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  __shared__ float s_warp[32];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = bdim >> 5;

  for (int i = tid; i < n; i += bdim) {
    s_a[i] = a[i];
    s_b[i] = b[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int n4 = n >> 2;
  const float4* __restrict__ sa4 = reinterpret_cast<const float4*>(s_a);
  const float4* __restrict__ sb4 = reinterpret_cast<const float4*>(s_b);
  float final_dot = 0.0f;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += bdim) {
      float4 va = sa4[i];
      float4 vb = sb4[i];
      acc = fmaf(va.x + p, vb.x, acc);
      acc = fmaf(va.y + p, vb.y, acc);
      acc = fmaf(va.z + p, vb.z, acc);
      acc = fmaf(va.w + p, vb.w, acc);
    }
    acc = tsvc_warp_sum(acc);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
      v = tsvc_warp_sum(v);
      if (lane == 0) final_dot = v;
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
    d_out[0] = final_dot;
  }
}

// The default block owns two float4 packets per lane. Keep the packets in
// registers and finish the reductions for all repetitions after one barrier.
__global__ void ts150_vdotr_smem_512_kernel(const float* __restrict__ a,
                                            const float* __restrict__ b, int n,
                                            float* __restrict__ d_out,
                                            uint64_t* __restrict__ d_cyc) {
  constexpr int threads = SMEM_THREADS;
  constexpr int warps = threads / 32;
  constexpr int group_count = threads / warps;
  static_assert(SMEM_MAX_N == 8 * threads && SMEM_REPS == 2 * group_count);
  alignas(16) __shared__ float s_a[SMEM_MAX_N];
  alignas(16) __shared__ float s_b[SMEM_MAX_N];
  __shared__ float s_partial[SMEM_REPS][warps];
  const int tid = threadIdx.x;
  for (int i = tid; i < n; i += threads) {
    s_a[i] = a[i];
    s_b[i] = b[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = clock64();
  __syncthreads();
  const int n4 = n >> 2;
  const auto* sa4 = reinterpret_cast<const float4*>(s_a);
  const auto* sb4 = reinterpret_cast<const float4*>(s_b);
  const float4 zeros = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 a0 = tid < n4 ? sa4[tid] : zeros;
  const float4 b0 = tid < n4 ? sb4[tid] : zeros;
  const float4 a1 = tid + threads < n4 ? sa4[tid + threads] : zeros;
  const float4 b1 = tid + threads < n4 ? sb4[tid + threads] : zeros;

#pragma unroll 1
  for (int r = 0; r < SMEM_REPS; ++r) {
    const float p = static_cast<float>(SMEM_REPS - 1 - r) * 1e-4f;
    float acc = fmaf(a0.x + p, b0.x, 0.0f);
    acc = fmaf(a0.y + p, b0.y, acc);
    acc = fmaf(a0.z + p, b0.z, acc);
    acc = fmaf(a0.w + p, b0.w, acc);
    float tail = fmaf(a1.x + p, b1.x, 0.0f);
    tail = fmaf(a1.y + p, b1.y, tail);
    tail = fmaf(a1.z + p, b1.z, tail);
    tail = fmaf(a1.w + p, b1.w, tail);
    const float sum = tsvc_warp_sum(acc + tail);
    if ((tid & 31) == 0) s_partial[r][tid / 32] = sum;
  }
  __syncthreads();

  // Each 16-lane group merges one repetition at a time. All 64 dots are
  // computed inside the clock64 interval; the final dot is returned in slot 0.
  const int group = tid / warps;
  const int lane = tid % warps;
  float first = s_partial[group][lane];
  float second = s_partial[group + group_count][lane];
#pragma unroll
  for (int delta = warps / 2; delta > 0; delta /= 2) {
    first += __shfl_down_sync(0xffffffffu, first, delta, warps);
    second += __shfl_down_sync(0xffffffffu, second, delta, warps);
  }
  __syncthreads();
  if (tid == 0) *d_cyc = clock64() - t0;
  if (lane == 0) {
    d_out[SMEM_REPS - 1 - group] = first;
    d_out[SMEM_REPS - 1 - group - group_count] = second;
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
    std::fprintf(stderr, "Unsupported --impl %s for ts150_vdotr\n",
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

  std::vector<float> h_a(n), h_b(n);
  tsvc_init_1d(h_a, 1, 1);
  tsvc_init_1d(h_b, 2, 2);
  for (int i = 1; i < n; i += 2) h_b[i] = -h_b[i];

  float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, (is_smem ? SMEM_REPS : 1) * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads =
      (cli.block_size > 0) ? cli.block_size : (is_smem ? SMEM_THREADS : 256);
  int blocks = is_smem ? 1 : ((n / 4 + threads - 1) / threads);
  if (!is_smem && blocks > dev.total_sms * 16) blocks = dev.total_sms * 16;
  if (!is_smem && cli.grid_cap > 0 && blocks > cli.grid_cap) blocks = cli.grid_cap;

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    auto launch = [&]() {
      if (threads == SMEM_THREADS) {
        ts150_vdotr_smem_512_kernel<<<1, SMEM_THREADS>>>(d_a, d_b, n, d_out, d_cyc);
      } else {
        ts150_vdotr_smem_kernel<<<1, threads>>>(d_a, d_b, n, SMEM_REPS, d_out, d_cyc);
      }
      CUDA_CHECK(cudaGetLastError());
    };
    timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
    CUDA_CHECK(cudaFree(d_cyc));
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    ts150_vdotr_full_kernel<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(d_a),
        reinterpret_cast<const float4*>(d_b), n / 4, d_out, probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = probe.count_active_sms(dev.total_sms);
    probe.destroy();

    auto launch = [&]() {
      CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
      ts150_vdotr_full_kernel<<<blocks, threads>>>(
          reinterpret_cast<const float4*>(d_a),
          reinterpret_cast<const float4*>(d_b), n / 4, d_out, nullptr);
      CUDA_CHECK(cudaGetLastError());
    };
    timing = measure_kernel_us(launch, cli.warmup, cli.iters);
  }

  float h_dot = 0.0f;
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(&h_dot, d_out, sizeof(float), cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    float ref_dot = ts150_vdotr_fp32(h_a.data(), h_b.data(), n);
    // Large FP32 dot product has O(sqrt(N)*eps) associative rounding difference.
    double tol = is_smem ? 1e-3 : 1e-2;
    vs = tsvc_verify_fp32(&h_dot, &ref_dot, 1, tol, 1e-3);
  } else {
    vs.passed = true;
  }

  BenchRecord rec;
  rec.case_id = "ts150_vdotr";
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
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 2.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem ? (threads == SMEM_THREADS ?
      "smem register packets + batched warp-shuffle merge" :
      "smem float4 + warp-shuffle reduction") :
      "full float4 + warp-shuffle + atomicAdd";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_out));
  return vs.passed ? 0 : 1;
}
