// ============================================================================
// File: app/gpu/aihot_fp32/ah06_argmax.cu
// Description:
//     CUDA benchmark for AH06 Row-wise Argmax (FP32):
//       idx[r] = earliest column achieving max_{c} in[r, c]
//     Links directly against app/aihot_fp32/ah06_argmax/ah06_argmax.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void argmax_fp32(const float* in, int* idx, int rows, int cols);
}

namespace {

__device__ __forceinline__ void argmax_combine(float& v, int& id, float ov, int oid) {
  if (ov > v || (ov == v && oid < id)) {
    v = ov;
    id = oid;
  }
}

__device__ __forceinline__ void warp_reduce_argmax(float& v, int& id) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, v, offset);
    int oid = __shfl_down_sync(0xffffffffu, id, offset);
    argmax_combine(v, id, ov, oid);
  }
}

__global__ void argmax_fp32_kernel(const float* __restrict__ in,
                                   int* __restrict__ idx, int rows, int cols,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float s_val[32];
  __shared__ int s_idx[32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const float* row = in + static_cast<size_t>(r) * cols;
    float best_v = -FLT_MAX;
    int best_i = cols;

    for (int c = tid; c < cols; c += blockDim.x) {
      float v = row[c];
      argmax_combine(best_v, best_i, v, c);
    }

    warp_reduce_argmax(best_v, best_i);
    if (lane == 0) {
      s_val[warp_id] = best_v;
      s_idx[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0) {
      float bv = (lane < num_warps) ? s_val[lane] : -FLT_MAX;
      int bi = (lane < num_warps) ? s_idx[lane] : cols;
      warp_reduce_argmax(bv, bi);
      if (lane == 0) idx[r] = bi;
    }
    __syncthreads();
  }
}

constexpr int SMEM_MAX_TOTAL = 8192;
constexpr int SMEM_MAX_ROWS = 256;
constexpr int SMEM_THREADS = 256;
constexpr int SMEM_REPS = 64;

__global__ void argmax_fp32_smem_kernel(const float* __restrict__ in,
                                        int* __restrict__ idx, int rows,
                                        int cols, int reps,
                                        uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_in[SMEM_MAX_TOTAL];
  __shared__ int s_out[SMEM_MAX_ROWS];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;
  const int total = rows * cols;

  for (int i = tid; i < total; i += blockDim.x) {
    s_in[i] = in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const bool vec4 = ((cols & 3) == 0);
  const int cols4 = cols >> 2;
  const float4* __restrict__ s_in4 = reinterpret_cast<const float4*>(s_in);

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    float delta = static_cast<float>(reps - 1 - rep) * 1e-4f;
    for (int r = warp_id; r < rows; r += num_warps) {
      float best_v = -FLT_MAX;
      int best_i = cols;
      if (vec4) {
        const float4* row4 = s_in4 + r * cols4;
        for (int c4 = lane; c4 < cols4; c4 += 32) {
          float4 v = row4[c4];
          int c0 = c4 << 2;
          argmax_combine(best_v, best_i, v.x + delta, c0);
          argmax_combine(best_v, best_i, v.y + delta, c0 + 1);
          argmax_combine(best_v, best_i, v.z + delta, c0 + 2);
          argmax_combine(best_v, best_i, v.w + delta, c0 + 3);
        }
      } else {
        const int base = r * cols;
        for (int c = lane; c < cols; c += 32) {
          argmax_combine(best_v, best_i, s_in[base + c] + delta, c);
        }
      }
      warp_reduce_argmax(best_v, best_i);
      if (lane == 0) s_out[r] = best_i;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int r = tid; r < rows; r += blockDim.x) {
    idx[r] = s_out[r];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int rows_ov = -1, cols_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_ov = std::atoi(argv[++i]);
    } else if (arg == "--cols" && i + 1 < argc) {
      cols_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah06_argmax\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int rows = 8, cols = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    rows = 8;
    cols = 8;
  } else if (cli.tier == "smem") {
    rows = 16;
    cols = 512;
    default_grid_cap = 1;
  } else if (cli.tier == "sm1") {
    rows = 512;
    cols = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    rows = 4096;
    cols = 4096;
  } else if (cli.tier == "custom") {
    rows = 1024;
    cols = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (rows_ov > 0) rows = rows_ov;
  if (cols_ov > 0) cols = cols_ov;
  const bool is_smem = (cli.tier == "smem" && cli.impl == "cuda_core");
  if (is_smem && (static_cast<size_t>(rows) * cols > SMEM_MAX_TOTAL ||
                  rows > SMEM_MAX_ROWS)) {
    std::fprintf(stderr,
                 "rows=%d, cols=%d exceeds SMEM limits (total<=%d, rows<=%d) "
                 "for --tier smem\n",
                 rows, cols, SMEM_MAX_TOTAL, SMEM_MAX_ROWS);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(rows) * cols;
  std::vector<float> h_in(total);
  std::vector<int> h_idx(rows, 0);
  for (size_t i = 0; i < total; ++i) {
    h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }

  float* d_in = nullptr;
  int* d_idx = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, total * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, static_cast<size_t>(rows) * sizeof(int)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  int default_threads = is_smem ? 512
                                : ((cols <= 32) ? 32 : ((cols <= 128) ? 128 : 256));
  int threads = (cli.block_size > 0) ? cli.block_size : default_threads;
  int blocks = is_smem ? 1 : rows;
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
      argmax_fp32_smem_kernel<<<1, threads>>>(d_in, d_idx, rows, cols,
                                              SMEM_REPS, d_cyc);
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
      argmax_fp32_kernel<<<blocks, threads>>>(d_in, d_idx, rows, cols, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, static_cast<size_t>(rows) * sizeof(int),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(rows);
  if (cli.verify) {
    std::vector<int> h_ref(rows, 0);
    argmax_fp32(h_in.data(), h_ref.data(), rows, cols);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(rows);
    for (int r = 0; r < rows; ++r) {
      if (h_idx[r] != h_ref[r]) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_idx));

  BenchRecord rec;
  rec.case_id = "ah06_argmax";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = is_smem
                       ? ("rows=" + std::to_string(rows) + ",cols=" +
                          std::to_string(cols) + ",reps=" +
                          std::to_string(SMEM_REPS))
                       : ("rows=" + std::to_string(rows) + ",cols=" +
                          std::to_string(cols));
  rec.denom_type = "input";
  rec.denom_count = is_smem
                        ? (static_cast<uint64_t>(SMEM_REPS) *
                           static_cast<uint64_t>(total))
                        : static_cast<uint64_t>(total);
  rec.flops = static_cast<double>(rec.denom_count);
  rec.bytes_moved =
      (is_smem ? static_cast<double>(SMEM_REPS) : 1.0) *
      (static_cast<double>(total) * sizeof(float) +
       static_cast<double>(rows) * sizeof(int));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem
                  ? "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, clock64)"
                  : "warp-shuffle row argmax with exact earliest-index tie break (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
