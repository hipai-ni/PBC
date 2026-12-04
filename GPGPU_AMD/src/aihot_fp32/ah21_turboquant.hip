// ============================================================================
// File: app/gpu/aihot_fp32/ah21_turboquant.cu
// Description:
//     CUDA benchmark for AH21 TurboQuant (INT32 integer contract matching
//     app/aihot_fp32/ah21_turboquant/ah21_turboquant.c):
//       Per-row LCG sign flip, span floor_log2 qshift, clamp & dequantize.
//     Links directly against ah21_turboquant.c (-Dmain=aihot_orig_main).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void turboquant_i(const int32_t* in, int32_t* out, int n, int d, int levels,
                  uint32_t seed);
}

namespace {

__device__ __forceinline__ int floor_log2_u_dev(uint32_t v) {
  if (v <= 1u) return 0;
  return 31 - __clz(v);
}

__global__ void turboquant_i_kernel(const int32_t* __restrict__ in,
                                    int32_t* __restrict__ out, int n, int d,
                                    int levels, uint32_t seed,
                                    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  for (int row = tid; row < n; row += stride) {
    uint32_t st = seed + static_cast<uint32_t>(row) * 2654435761u;
    int32_t rot[8];
    int32_t smin = 0, smax = 0;
    const int32_t* in_row = in + static_cast<size_t>(row) * d;
    int32_t* out_row = out + static_cast<size_t>(row) * d;

    for (int j = 0; j < d; ++j) {
      st = st * 1664525u + 1013904223u;
      int32_t v = in_row[j];
      int32_t rv = (st & 1u) ? v : -v;
      rot[j] = rv;
      if (j == 0 || rv < smin) smin = rv;
      if (j == 0 || rv > smax) smax = rv;
    }

    int qshift = floor_log2_u_dev(static_cast<uint32_t>(smax - smin));
    qshift = (qshift > 2) ? (qshift - 2) : 0;

    for (int j = 0; j < d; ++j) {
      int q = (rot[j] - smin) >> qshift;
      if (q < 0) q = 0;
      if (q >= levels) q = levels - 1;
      out_row[j] = smin + (q << qshift);
    }
  }
}

constexpr int SMEM_N = 512;
constexpr int SMEM_D = 8;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 128;

__global__ void turboquant_i_smem_kernel(const int32_t* __restrict__ in,
                                         int32_t* __restrict__ out, int levels,
                                         uint32_t seed, int reps,
                                         uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_in[SMEM_D][SMEM_N];
  __shared__ int32_t s_out[SMEM_D][SMEM_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int row = tid; row < SMEM_N; row += bdim) {
    for (int j = 0; j < SMEM_D; ++j) {
      s_in[j][row] = in[row * SMEM_D + j];
    }
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const int32_t bias = reps - 1 - rep;
    for (int row = tid; row < SMEM_N; row += bdim) {
      uint32_t st = seed + static_cast<uint32_t>(row) * 2654435761u;
      int32_t rot[SMEM_D];
      int32_t smin = 0, smax = 0;
#pragma unroll
      for (int j = 0; j < SMEM_D; ++j) {
        st = st * 1664525u + 1013904223u;
        int32_t v = s_in[j][row] + bias;
        int32_t rv = (st & 1u) ? v : -v;
        rot[j] = rv;
        if (j == 0 || rv < smin) smin = rv;
        if (j == 0 || rv > smax) smax = rv;
      }
      int qshift = floor_log2_u_dev(static_cast<uint32_t>(smax - smin));
      qshift = (qshift > 2) ? (qshift - 2) : 0;
#pragma unroll
      for (int j = 0; j < SMEM_D; ++j) {
        int q = (rot[j] - smin) >> qshift;
        if (q < 0) q = 0;
        if (q >= levels) q = levels - 1;
        s_out[j][row] = smin + (q << qshift);
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int row = tid; row < SMEM_N; row += bdim) {
    for (int j = 0; j < SMEM_D; ++j) {
      out[row * SMEM_D + j] = s_out[j][row];
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, d_ov = -1;
  const int levels = 4;
  const uint32_t seed = 1u;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah21_turboquant\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t total = static_cast<size_t>(SMEM_N) * SMEM_D;
    const size_t bytes = total * sizeof(int32_t);
    std::vector<int32_t> h_in(total), h_out(total, 0);
    for (size_t i = 0; i < total; ++i) {
      h_in[i] = static_cast<int32_t>((i % 65) - 32) * 3;
    }

    int32_t *d_in = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    });

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch = [&]() {
      turboquant_i_smem_kernel<<<1, smem_threads>>>(d_in, d_out, levels, seed,
                                                    SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      std::vector<int32_t> h_ref(total, 0);
      turboquant_i(h_in.data(), h_ref.data(), SMEM_N, SMEM_D, levels, seed);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        if (h_out[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah21_turboquant";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(SMEM_N) + ",D=" + std::to_string(SMEM_D) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(total) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 0.0;
    rec.bytes_moved = 2.0 * static_cast<double>(bytes) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident INT32 TurboQuant (transposed zero-bank-conflict, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 1, d = 2;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 1;
    d = 2;
  } else if (cli.tier == "sm1") {
    n = 32768;
    d = 8;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 2097152;
    d = 8;
  } else if (cli.tier == "custom") {
    n = 131072;
    d = 8;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (d_ov > 0) d = d_ov;
  if (d <= 0 || d > 8) {
    std::fprintf(stderr, "ah21_turboquant requires 1 <= d <= 8 (got %d)\n", d);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(n) * d;
  const size_t bytes = total * sizeof(int32_t);
  std::vector<int32_t> h_in(total), h_out(total, 0);
  if (cli.tier == "upu" && n == 1 && d == 2) {
    h_in[0] = 2;
    h_in[1] = 6;
  } else {
    for (size_t i = 0; i < total; ++i) {
      h_in[i] = static_cast<int32_t>((i % 65) - 32) * 3;
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (n <= 64) ? 64 : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    turboquant_i_kernel<<<blocks, threads>>>(d_in, d_out, n, d, levels, seed,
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    std::vector<int32_t> h_ref(total, 0);
    turboquant_i(h_in.data(), h_ref.data(), n, d, levels, seed);
    vs.mode = "full";
    vs.checked_elements = total;
    for (size_t i = 0; i < total; ++i) {
      if (h_out[i] != h_ref[i]) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah21_turboquant";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "INT32 LCG + floor_log2 + quantize matching ah21_turboquant.c (INT32 CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
