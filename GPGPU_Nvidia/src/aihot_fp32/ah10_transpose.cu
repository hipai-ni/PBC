// ============================================================================
// File: app/gpu/aihot_fp32/ah10_transpose.cu
// Description:
//     CUDA benchmark for AH10 Matrix Transpose (FP32): out[k, m] = in[m, k].
//     Uses 32x32 shared-memory tile (+1 bank-conflict padding) for coalesced
//     reads and writes.
//     Links directly against app/aihot_fp32/ah10_transpose/ah10_transpose.c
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
void transpose_fp32(const float* in, float* out, int M, int K);
}

namespace {

constexpr int TILE_DIM = 32;
constexpr int BLOCK_ROWS = 8;

__global__ void transpose_fp32_kernel(const float* __restrict__ in,
                                      float* __restrict__ out, int M, int K,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float tile[TILE_DIM][TILE_DIM + 1];

  const int tiles_x = (K + TILE_DIM - 1) / TILE_DIM;
  const int tiles_y = (M + TILE_DIM - 1) / TILE_DIM;
  const int total_tiles = tiles_x * tiles_y;

  for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
    const int bx = t % tiles_x;
    const int by = t / tiles_x;

    const int in_col = bx * TILE_DIM + threadIdx.x;
    const int in_row_base = by * TILE_DIM + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
      int r = in_row_base + j;
      if (r < M && in_col < K) {
        tile[threadIdx.y + j][threadIdx.x] = in[static_cast<size_t>(r) * K + in_col];
      }
    }
    __syncthreads();

    const int out_col = by * TILE_DIM + threadIdx.x;
    const int out_row_base = bx * TILE_DIM + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
      int r = out_row_base + j;
      if (r < K && out_col < M) {
        out[static_cast<size_t>(r) * M + out_col] = tile[threadIdx.x][threadIdx.y + j];
      }
    }
    __syncthreads();
  }
}

constexpr int TR_SMEM_DIM = 64;

__global__ void transpose_smem_kernel(const float* __restrict__ in,
                                      float* __restrict__ out, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  // +1 padding avoids 32-way bank conflicts during column reads/writes (33.3KB total)
  __shared__ float s_in[TR_SMEM_DIM][TR_SMEM_DIM + 1];
  __shared__ float s_out[TR_SMEM_DIM][TR_SMEM_DIM + 1];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < TR_SMEM_DIM * TR_SMEM_DIM; i += bdim) {
    s_in[i / TR_SMEM_DIM][i % TR_SMEM_DIM] = in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    for (int i = tid; i < TR_SMEM_DIM * TR_SMEM_DIM; i += bdim) {
      int r = i >> 6;
      int c = i & 63;
      s_out[c][r] = s_in[r][c];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  for (int i = tid; i < TR_SMEM_DIM * TR_SMEM_DIM; i += bdim) {
    out[i] = s_out[i / TR_SMEM_DIM][i % TR_SMEM_DIM];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int m_ov = -1, k_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m_ov = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah10_transpose\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int M = TR_SMEM_DIM, K = TR_SMEM_DIM, reps = 64;
    const size_t total = static_cast<size_t>(M) * K;
    const size_t bytes = total * sizeof(float);
    std::vector<float> h_in(total), h_out(total, 0.0f);
    for (size_t i = 0; i < total; ++i) h_in[i] = static_cast<float>((i % 97) - 48) * 0.25f;
    float *d_in = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    const int smem_threads = (cli.block_size > 0) ? cli.block_size : 1024;
    for (int i = 0; i < cli.warmup; ++i) transpose_smem_kernel<<<1, smem_threads>>>(d_in, d_out, reps, d_cyc);
    CUDA_CHECK(cudaDeviceSynchronize());
    int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_s, cyc_s;
    us_s.reserve(runs); cyc_s.reserve(runs);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int i = 0; i < runs; ++i) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      transpose_smem_kernel<<<1, smem_threads>>>(d_in, d_out, reps, d_cyc);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      us_s.push_back(static_cast<double>(ms) * 1000.0);
      uint64_t hc = 0;
      CUDA_CHECK(cudaMemcpy(&hc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_s.push_back(static_cast<double>(hc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    std::sort(us_s.begin(), us_s.end());
    std::sort(cyc_s.begin(), cyc_s.end());
    double med_cyc = cyc_s[cyc_s.size() / 2];
    double sum_us = 0.0; for (double v : us_s) sum_us += v;
    TimingStats timing;
    timing.min_us = us_s.front();
    timing.mean_us = sum_us / static_cast<double>(us_s.size());
    timing.median_us = us_s[us_s.size() / 2];
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_s.size()));
    if (p95_idx > 0) --p95_idx;
    if (p95_idx >= us_s.size()) p95_idx = us_s.size() - 1;
    timing.p95_us = us_s[p95_idx];
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    VerifyStats vs; vs.total_elements = total;
    if (cli.verify) {
      std::vector<float> h_ref(total, 0.0f);
      transpose_fp32(h_in.data(), h_ref.data(), M, K);
      vs.mode = "full"; vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0) ++vs.mismatch_count;
      }
      vs.max_rel_err = vs.max_abs_err; vs.passed = (vs.mismatch_count == 0);
    } else vs.passed = true;
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_cyc));
    BenchRecord rec;
    rec.case_id = "ah10_transpose"; rec.suite = "aihot_fp32"; rec.tier = "smem"; rec.impl = cli.impl;
    rec.precision = "fp32"; rec.shape_desc = "M=64,K=64,REPS=64(SMEM)"; rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(reps) * total; rec.flops = 0.0;
    rec.bytes_moved = 2.0 * static_cast<double>(reps) * bytes; rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads); rec.active_sms = 1; rec.smem_hw_cycles = med_cyc; rec.timing = timing; rec.verify = vs;
    rec.notes = "pure in-SMEM/LDS clock64 padded FP32 transpose (1 SM/CU)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int M = 32, K = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    M = 32;
    K = 32;
  } else if (cli.tier == "sm1") {
    M = 512;
    K = 512;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    M = 4096;
    K = 4096;
  } else if (cli.tier == "custom") {
    M = 1024;
    K = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_ov > 0) M = m_ov;
  if (k_ov > 0) K = k_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(M) * K;
  const size_t bytes = total * sizeof(float);
  std::vector<float> h_in(total), h_out(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    h_in[i] = static_cast<float>((i % 97) - 48) * 0.25f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int tiles_x = (K + TILE_DIM - 1) / TILE_DIM;
  const int tiles_y = (M + TILE_DIM - 1) / TILE_DIM;
  int blocks = tiles_x * tiles_y;
  if (blocks > dev.total_sms * 64) blocks = dev.total_sms * 64;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;
  dim3 block_dim(TILE_DIM, BLOCK_ROWS);

  auto launch = [&](uint32_t* sm_hits) {
    transpose_fp32_kernel<<<blocks, block_dim>>>(d_in, d_out, M, K, sm_hits);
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
    std::vector<float> h_ref(total, 0.0f);
    transpose_fp32(h_in.data(), h_ref.data(), M, K);
    vs.mode = "full";
    vs.checked_elements = total;
    for (size_t i = 0; i < total; ++i) {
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

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah10_transpose";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "M=" + std::to_string(M) + ",K=" + std::to_string(K);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = "32x8";
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "32x32 padded shared-memory coalesced FP32 transpose (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
