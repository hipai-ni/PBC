// ============================================================================
// File: app/gpu/aihot_fp32/ah31_block_scale.cu
// Description:
//     CUDA benchmark for AH31 Block Scale (INT32 contract matching
//     app/aihot_fp32/ah31_block_scale/ah31_block_scale.c):
//       amax = max(|x|); scale = flo(amax); y[i] = x[i] << (30 - scale).
//     Links directly against ah31_block_scale.c (-Dmain=aihot_orig_main).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void block_scale_i(const int32_t* x, int n, int32_t* scale, int32_t* y);
}

namespace {

__global__ void block_scale_i_kernel(const int32_t* __restrict__ x,
                                     int32_t* __restrict__ scales,
                                     int32_t* __restrict__ y, int num_groups,
                                     int n, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  for (int g = tid; g < num_groups; g += stride) {
    const int32_t* gx = x + static_cast<size_t>(g) * n;
    int32_t* gy = y + static_cast<size_t>(g) * n;

    uint32_t amax = 0u;
    for (int i = 0; i < n; ++i) {
      int32_t s = gx[i];
      uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
      if (a > amax) amax = a;
    }

    int e = (amax == 0u) ? -1 : (31 - __clz(amax));
    scales[g] = (e < 0) ? static_cast<int32_t>(0xffffffffu) : e;
    uint32_t sh = (e < 0 || e > 30) ? 0u : static_cast<uint32_t>(30 - e);
    for (int i = 0; i < n; ++i) {
      gy[i] = static_cast<int32_t>(static_cast<uint32_t>(gx[i]) << sh);
    }
  }
}

constexpr int SMEM_G = 256;
constexpr int SMEM_N = 16;
constexpr int SMEM_THREADS = 1024;  // 4 threads/group, int4 LDS.128/STS.128
constexpr int SMEM_REPS = 128;

// 4 threads/group (1024 threads = 32 warps): contiguous int4 LDS.128/STS.128 + 2-step shfl_xor.
__global__ void block_scale_i_smem_kernel(const int32_t* __restrict__ x,
                                          int32_t* __restrict__ scales,
                                          int32_t* __restrict__ y, int reps,
                                          uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ int32_t s_x[SMEM_G * SMEM_N];
  alignas(16) __shared__ int32_t s_y[SMEM_G * SMEM_N];
  __shared__ int32_t s_scales[SMEM_G];

  const int tid = threadIdx.x;
  const int grp = tid >> 2;   // 0..255
  const int sub = tid & 3;    // 0..3
  const int4* __restrict__ g_x4 = reinterpret_cast<const int4*>(x);
  int4* __restrict__ s_x4 = reinterpret_cast<int4*>(s_x);
  int4* __restrict__ s_y4 = reinterpret_cast<int4*>(s_y);
  s_x4[tid] = g_x4[tid];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const int32_t bias = reps - 1 - rep;
    int4 v = s_x4[tid];
    int32_t s0 = v.x + bias, s1 = v.y + bias, s2 = v.z + bias, s3 = v.w + bias;
    uint32_t a0 = static_cast<uint32_t>(s0 < 0 ? -s0 : s0);
    uint32_t a1 = static_cast<uint32_t>(s1 < 0 ? -s1 : s1);
    uint32_t a2 = static_cast<uint32_t>(s2 < 0 ? -s2 : s2);
    uint32_t a3 = static_cast<uint32_t>(s3 < 0 ? -s3 : s3);
    uint32_t amax = max(max(a0, a1), max(a2, a3));
    amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    int e = (amax == 0u) ? -1 : (31 - __clz(amax));
    if (sub == 0) s_scales[grp] = (e < 0) ? static_cast<int32_t>(0xffffffffu) : e;
    uint32_t sh = (e < 0 || e > 30) ? 0u : static_cast<uint32_t>(30 - e);
    s_y4[tid] = make_int4(
        static_cast<int32_t>(static_cast<uint32_t>(s0) << sh),
        static_cast<int32_t>(static_cast<uint32_t>(s1) << sh),
        static_cast<int32_t>(static_cast<uint32_t>(s2) << sh),
        static_cast<int32_t>(static_cast<uint32_t>(s3) << sh));
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  if (sub == 0) scales[grp] = s_scales[grp];
  int4* __restrict__ g_y4 = reinterpret_cast<int4*>(y);
  g_y4[tid] = s_y4[tid];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int g_ov = -1, n_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--groups" && i + 1 < argc) {
      g_ov = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah31_block_scale\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t total = static_cast<size_t>(SMEM_G) * SMEM_N;
    std::vector<int32_t> h_x(total), h_y(total, 0), h_scales(SMEM_G, 0);
    for (size_t i = 0; i < total; ++i) {
      h_x[i] = static_cast<int32_t>((i % 63) - 31);
    }

    int32_t *d_x = nullptr, *d_y = nullptr, *d_scales = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, static_cast<size_t>(SMEM_G) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      block_scale_i_smem_kernel<<<1, SMEM_THREADS>>>(d_x, d_scales, d_y,
                                                     SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales,
                            static_cast<size_t>(SMEM_G) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total + static_cast<size_t>(SMEM_G);
    if (cli.verify) {
      std::vector<int32_t> ref_y(SMEM_N, 0);
      int32_t ref_s = 0;
      vs.mode = "full";
      vs.checked_elements = vs.total_elements;
      for (int g = 0; g < SMEM_G; ++g) {
        block_scale_i(h_x.data() + static_cast<size_t>(g) * SMEM_N, SMEM_N,
                      &ref_s, ref_y.data());
        if (h_scales[g] != ref_s) ++vs.mismatch_count;
        const int32_t* gy = h_y.data() + static_cast<size_t>(g) * SMEM_N;
        for (int i = 0; i < SMEM_N; ++i) {
          if (gy[i] != ref_y[i]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah31_block_scale";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "groups=" + std::to_string(SMEM_G) + ",n=" +
                     std::to_string(SMEM_N) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(total) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 0.0;
    rec.bytes_moved = (2.0 * static_cast<double>(total) +
                       static_cast<double>(SMEM_G)) *
                      sizeof(int32_t) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident INT32 block scale (transposed zero-bank-conflict, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int groups = 1, n = 4;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    groups = 1;
    n = 4;
  } else if (cli.tier == "sm1") {
    groups = 16384;
    n = 16;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    groups = 1048576;
    n = 16;
  } else if (cli.tier == "custom") {
    groups = 65536;
    n = 16;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (g_ov > 0) groups = g_ov;
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(groups) * n;
  std::vector<int32_t> h_x(total), h_y(total, 0), h_scales(groups, 0);
  if (cli.tier == "upu" && groups == 1 && n == 4) {
    h_x = {1, 6, 3, 2};
  } else {
    for (size_t i = 0; i < total; ++i) {
      h_x[i] = static_cast<int32_t>((i % 63) - 31);
    }
  }

  int32_t *d_x = nullptr, *d_y = nullptr, *d_scales = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_scales, static_cast<size_t>(groups) * sizeof(int32_t)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  });

  const int threads = (groups <= 64) ? 64 : 256;
  int blocks = (groups + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    block_scale_i_kernel<<<blocks, threads>>>(d_x, d_scales, d_y, groups, n,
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
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales,
                          static_cast<size_t>(groups) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total + static_cast<size_t>(groups);
  if (cli.verify) {
    const int check_g = (groups <= 4096) ? groups : 1024;
    std::vector<int32_t> ref_y(n, 0);
    int32_t ref_s = 0;
    vs.mode = (check_g == groups) ? "full" : "sampled_groups";
    vs.checked_elements = static_cast<size_t>(check_g) * (n + 1);
    for (int s = 0; s < check_g; ++s) {
      int g = (check_g == 1) ? 0 : (s * (groups - 1)) / (check_g - 1);
      block_scale_i(h_x.data() + static_cast<size_t>(g) * n, n, &ref_s,
                    ref_y.data());
      if (h_scales[g] != ref_s) ++vs.mismatch_count;
      const int32_t* gy = h_y.data() + static_cast<size_t>(g) * n;
      for (int i = 0; i < n; ++i) {
        if (gy[i] != ref_y[i]) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_scales));

  BenchRecord rec;
  rec.case_id = "ah31_block_scale";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "groups=" + std::to_string(groups) + ",n=" + std::to_string(n);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  rec.bytes_moved = (2.0 * static_cast<double>(total) +
                     static_cast<double>(groups)) *
                    sizeof(int32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "INT32 amax + __clz(FLO) + shift block scale matching ah31_block_scale.c (INT32 CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
