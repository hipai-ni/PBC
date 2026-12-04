// ============================================================================
// File: app/gpu/aihot_fp32/ah13_gather.cu
// Description:
//     CUDA benchmark for AH13 Embedding Gather (FP32):
//       out[i, j] = table[idx[i], j]
//     Links directly against app/aihot_fp32/ah13_gather/ah13_gather.c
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
void gather_fp32(const float* table, const int* idx, float* out, int n, int d);
}

namespace {

__global__ void gather_fp32_kernel(const float* __restrict__ table,
                                   const int* __restrict__ idx,
                                   float* __restrict__ out, int n, int d,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const bool vec4 = ((d & 3) == 0);
  const int d4 = d >> 2;

  for (int i = blockIdx.x; i < n; i += gridDim.x) {
    const int row_idx = idx[i];
    const float* src = table + static_cast<size_t>(row_idx) * d;
    float* dst = out + static_cast<size_t>(i) * d;
    if (vec4) {
      const float4* src4 = reinterpret_cast<const float4*>(src);
      float4* dst4 = reinterpret_cast<float4*>(dst);
      for (int c4 = threadIdx.x; c4 < d4; c4 += blockDim.x) {
        dst4[c4] = src4[c4];
      }
    } else {
      for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dst[c] = src[c];
      }
    }
  }
}

constexpr int SMEM_N = 128;
constexpr int SMEM_D = 32;
constexpr int SMEM_V = 128;
constexpr int SMEM_TABLE_ELEMS = SMEM_V * SMEM_D;  // 4096 floats = 16 KB
constexpr int SMEM_OUT_ELEMS = SMEM_N * SMEM_D;    // 4096 floats = 16 KB
constexpr int SMEM_THREADS = 1024;
constexpr int SMEM_REPS = 64;

__global__ void gather_fp32_smem_kernel(const float* __restrict__ table,
                                        const int* __restrict__ idx,
                                        float* __restrict__ out, int reps,
                                        uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_table[SMEM_TABLE_ELEMS];
  alignas(16) __shared__ float s_out[SMEM_OUT_ELEMS];
  __shared__ int s_idx[SMEM_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < SMEM_TABLE_ELEMS; i += bdim) {
    s_table[i] = table[i];
  }
  for (int i = tid; i < SMEM_N; i += bdim) {
    s_idx[i] = idx[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_table4 = reinterpret_cast<const float4*>(s_table);
  float4* __restrict__ s_out4 = reinterpret_cast<float4*>(s_out);
  constexpr int SMEM_OUT_VEC4 = SMEM_OUT_ELEMS >> 2;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const int shift = (reps - 1 - r) & (SMEM_V - 1);
    for (int pos4 = tid; pos4 < SMEM_OUT_VEC4; pos4 += bdim) {
      const int row = pos4 >> 3;
      const int col4 = pos4 & 7;
      const int src_row = (s_idx[row] + shift) & (SMEM_V - 1);
      s_out4[pos4] = s_table4[(src_row << 3) + col4];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_OUT_ELEMS; i += bdim) {
    out[i] = s_out[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1, d_ov = -1, vocab_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else if (arg == "--vocab" && i + 1 < argc) {
      vocab_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah13_gather\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem" && cli.impl == "cuda_core") {
    constexpr int n = SMEM_N;
    constexpr int d = SMEM_D;
    constexpr int vocab = SMEM_V;
    constexpr size_t table_elems = static_cast<size_t>(SMEM_TABLE_ELEMS);
    constexpr size_t out_elems = static_cast<size_t>(SMEM_OUT_ELEMS);

    std::vector<float> h_table(table_elems);
    std::vector<int> h_idx(n);
    std::vector<float> h_out(out_elems, 0.0f);
    for (size_t i = 0; i < table_elems; ++i) {
      h_table[i] = static_cast<float>((i % 61) - 30) * 0.125f;
    }
    uint32_t rng = 0x13579bdfu;
    for (int i = 0; i < n; ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_idx[i] = static_cast<int>(rng % static_cast<uint32_t>(vocab));
    }

    float *d_table = nullptr, *d_out = nullptr;
    int* d_idx = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_table, table_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), table_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(),
                            static_cast<size_t>(n) * sizeof(int),
                            cudaMemcpyHostToDevice));
    });

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch_smem = [&]() {
      gather_fp32_smem_kernel<<<1, smem_threads>>>(d_table, d_idx, d_out,
                                                   SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) launch_smem();
    CUDA_CHECK(cudaDeviceSynchronize());

    const int runs = (cli.iters > 0) ? cli.iters : 1;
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

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    auto calc_median = [](const std::vector<double>& v) -> double {
      size_t mid = v.size() / 2;
      return (v.size() % 2 == 1) ? v[mid] : (0.5 * (v[mid - 1] + v[mid]));
    };

    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = calc_median(us_samples);
    size_t p95_idx =
        static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems;
    if (cli.verify) {
      std::vector<float> h_ref(out_elems, 0.0f);
      gather_fp32(h_table.data(), h_idx.data(), h_ref.data(), n, d);
      vs.mode = "full";
      vs.checked_elements = out_elems;
      for (size_t i = 0; i < out_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0) ++vs.mismatch_count;
      }
      vs.max_rel_err = vs.max_abs_err;
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_table));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah13_gather";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d) +
                     ",V=" + std::to_string(vocab) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_REPS) * out_elems;
    rec.flops = 0.0;
    rec.bytes_moved =
        static_cast<double>(SMEM_REPS) *
        (2.0 * static_cast<double>(out_elems) * sizeof(float) +
         static_cast<double>(n) * sizeof(int));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS embedding gather (N=128,D=32,V=128, 32.5KB SMEM, grid=1, block=512, 64 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 32, d = 32, vocab = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 32;
    d = 32;
    vocab = 64;
  } else if (cli.tier == "sm1") {
    n = 1024;
    d = 256;
    vocab = 4096;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16384;
    d = 1024;
    vocab = 32768;
  } else if (cli.tier == "custom") {
    n = 4096;
    d = 512;
    vocab = 8192;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (d_ov > 0) d = d_ov;
  if (vocab_ov > 0) vocab = vocab_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t table_elems = static_cast<size_t>(vocab) * d;
  const size_t out_elems = static_cast<size_t>(n) * d;
  std::vector<float> h_table(table_elems);
  std::vector<int> h_idx(n);
  std::vector<float> h_out(out_elems, 0.0f);

  for (size_t i = 0; i < table_elems; ++i) {
    h_table[i] = static_cast<float>((i % 61) - 30) * 0.125f;
  }
  uint32_t rng = 0x13579bdfu;
  for (int i = 0; i < n; ++i) {
    rng = rng * 1664525u + 1013904223u;
    h_idx[i] = static_cast<int>(rng % static_cast<uint32_t>(vocab));
  }

  float *d_table = nullptr, *d_out = nullptr;
  int* d_idx = nullptr;
  CUDA_CHECK(cudaMalloc(&d_table, table_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(n) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), table_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), static_cast<size_t>(n) * sizeof(int),
                          cudaMemcpyHostToDevice));
  });

  int threads = 256;
  if (d <= 32) {
    threads = 32;
  } else if (d <= 256) {
    threads = 64;
  }
  int blocks = n;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    gather_fp32_kernel<<<blocks, threads>>>(d_table, d_idx, d_out, n, d, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = out_elems;
  if (cli.verify) {
    std::vector<float> h_ref(out_elems, 0.0f);
    gather_fp32(h_table.data(), h_idx.data(), h_ref.data(), n, d);
    vs.mode = "full";
    vs.checked_elements = out_elems;
    for (size_t i = 0; i < out_elems; ++i) {
      double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
      if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      if (diff > 0.0) ++vs.mismatch_count;
    }
    vs.max_rel_err = vs.max_abs_err;
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_table));
  CUDA_CHECK(cudaFree(d_idx));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah13_gather";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",D=" + std::to_string(d) +
                   ",V=" + std::to_string(vocab);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(out_elems);
  rec.flops = 0.0;
  rec.bytes_moved = 2.0 * static_cast<double>(out_elems) * sizeof(float) +
                    static_cast<double>(n) * sizeof(int);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "row-wise float4 coalesced FP32 embedding gather (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
