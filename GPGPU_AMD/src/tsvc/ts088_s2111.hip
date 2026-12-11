// ============================================================================
// File: ts088_s2111.cu
// Description:
//     GPU benchmark for TSVC ts088_s2111 (2D wavefront recurrence):
//       aa[j*m + i] = (aa[j*m + i - 1] + aa[(j - 1)*m + i]) / 1.9f
//     Supports 2 implementations (--impl):
//       - cuda_core       : Single 2D matrix anti-diagonal wavefront
//       - cuda_core_batch : Batch of independent 16x16 matrices (throughput)
//     Links against ref_c/tsvc/ts088_s2111.c (-DTSVC_NO_MAIN) for CPU golden.
// ============================================================================

#include "tsvc_common.cuh"

extern "C" {
float ts088_s2111_fp32(float* aa, int m);
}

namespace {

constexpr int SMEM_SINGLE_M = 64;
constexpr int SMEM_SINGLE_REPS = 16;

constexpr int SMEM_BATCH = 32;
constexpr int SMEM_BATCH_M = 16;
constexpr int SMEM_BATCH_REPS = 64;

// Single-matrix SMEM wavefront (1 block, anti-diagonal parallelism)
__global__ void ts088_s2111_single_smem_kernel(const float* __restrict__ init_aa,
                                               float* __restrict__ out_aa,
                                               int m, int reps,
                                               uint64_t* __restrict__ d_cyc) {
  __shared__ float s_aa[SMEM_SINGLE_M * SMEM_SINGLE_M];
  __shared__ float s_top[SMEM_SINGLE_M];
  __shared__ float s_left[SMEM_SINGLE_M];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  if (tid < m) {
    s_top[tid] = init_aa[tid];
    s_left[tid] = init_aa[tid * m];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float inv19 = 1.0f / 1.9f;
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    if (tid < m) {
      s_aa[tid] = s_top[tid] + p;
      s_aa[tid * m] = s_left[tid] + p;
    }
    __syncthreads();
    for (int d = 2; d <= 2 * (m - 1); ++d) {
      int j_min = (d - (m - 1) > 1) ? (d - (m - 1)) : 1;
      int j_max = (d - 1 < m - 1) ? (d - 1) : (m - 1);
      int count = j_max - j_min + 1;
      for (int k = tid; k < count; k += bdim) {
        int j = j_min + k;
        int i = d - j;
        s_aa[j * m + i] = (s_aa[j * m + (i - 1)] + s_aa[(j - 1) * m + i]) * inv19;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }
  for (int idx = tid; idx < m * m; idx += bdim) {
    out_aa[idx] = s_aa[idx];
  }
}

// Single-matrix full-GPU tiled wavefront step: processes all 32x32 tiles on tile-diagonal td
constexpr int TILE = 32;
__global__ void ts088_s2111_tile_diag_kernel(float* __restrict__ aa, int m,
                                             int td, int tile_j_min,
                                             uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tj = tile_j_min + static_cast<int>(blockIdx.x);
  const int ti = td - tj;
  const int j0 = 1 + tj * TILE;
  const int i0 = 1 + ti * TILE;
  const int tile_h = min(TILE, m - j0);
  const int tile_w = min(TILE, m - i0);
  if (tile_h <= 0 || tile_w <= 0) return;

  __shared__ float s_tile[TILE + 1][TILE + 1];
  const int tid = threadIdx.x;
  if (tid < tile_w) s_tile[0][tid + 1] = aa[(j0 - 1) * m + (i0 + tid)];
  if (tid < tile_h) s_tile[tid + 1][0] = aa[(j0 + tid) * m + (i0 - 1)];
  __syncthreads();

  for (int d = 0; d <= (tile_h - 1) + (tile_w - 1); ++d) {
    int lj_min = (d - (tile_w - 1) > 0) ? (d - (tile_w - 1)) : 0;
    int lj_max = (d < tile_h - 1) ? d : (tile_h - 1);
    int lj = lj_min + tid;
    if (lj <= lj_max) {
      int li = d - lj;
      s_tile[lj + 1][li + 1] = (s_tile[lj + 1][li] + s_tile[lj][li + 1]) / 1.9f;
    }
    __syncthreads();
  }

  for (int idx = tid; idx < tile_h * tile_w; idx += blockDim.x) {
    int lj = idx / tile_w;
    int li = idx % tile_w;
    aa[(j0 + lj) * m + (i0 + li)] = s_tile[lj + 1][li + 1];
  }
}

// Batch SMEM: 32 independent 16x16 matrices (32KB SMEM), 16 threads/matrix (512 threads)
__global__ void ts088_s2111_batch_smem_kernel(const float* __restrict__ init_aa,
                                              float* __restrict__ out_aa,
                                              int reps,
                                              uint64_t* __restrict__ d_cyc) {
  constexpr int M = SMEM_BATCH_M;
  __shared__ float s_aa[SMEM_BATCH][M * M];
  __shared__ float s_top[SMEM_BATCH][M];
  __shared__ float s_left[SMEM_BATCH][M];

  const int tid = threadIdx.x;
  const int mat = tid >> 4;    // 0..31
  const int lane = tid & 15;   // 0..15

  if (mat < SMEM_BATCH) {
    const float* base = init_aa + mat * (M * M);
    s_top[mat][lane] = base[lane];
    s_left[mat][lane] = base[lane * M];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float inv19 = 1.0f / 1.9f;
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float p = static_cast<float>(reps - 1 - r) * 1e-4f;
    if (mat < SMEM_BATCH) {
      s_aa[mat][lane] = s_top[mat][lane] + p;
      s_aa[mat][lane * M] = s_left[mat][lane] + p;
    }
    __syncthreads();
    for (int d = 2; d <= 2 * (M - 1); ++d) {
      int j_min = (d - (M - 1) > 1) ? (d - (M - 1)) : 1;
      int j_max = (d - 1 < M - 1) ? (d - 1) : (M - 1);
      int j = j_min + lane;
      if (mat < SMEM_BATCH && j <= j_max) {
        int i = d - j;
        s_aa[mat][j * M + i] =
            (s_aa[mat][j * M + (i - 1)] + s_aa[mat][(j - 1) * M + i]) * inv19;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }
  for (int idx = tid; idx < SMEM_BATCH * M * M; idx += blockDim.x) {
    out_aa[idx] = s_aa[idx / (M * M)][idx % (M * M)];
  }
}

// Scalar fallback for block-size overrides outside the wavefront layout.
__global__ void ts088_s2111_batch_scalar_kernel(const float* __restrict__ init_aa,
                                              float* __restrict__ out_aa,
                                              int batch, int m,
                                              uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  const float inv19 = 1.0f / 1.9f;
  const int sz = m * m;
  for (int b = idx; b < batch; b += stride) {
    const float* src = init_aa + static_cast<size_t>(b) * sz;
    float* dst = out_aa + static_cast<size_t>(b) * sz;
    float row[16];
    for (int i = 0; i < m; ++i) {
      row[i] = src[i];
      dst[i] = row[i];
    }
    for (int j = 1; j < m; ++j) {
      float left = src[j * m];
      dst[j * m] = left;
      row[0] = left;
      for (int i = 1; i < m; ++i) {
        float val = (left + row[i]) * inv19;
        dst[j * m + i] = val;
        left = val;
        row[i] = val;
      }
    }
  }
}

// One half-wave per matrix. A lane carries the previous row in a register;
// shuffling from the preceding lane supplies the west value on each diagonal.
// Write back row by row so adjacent lanes write adjacent global addresses.
constexpr int BATCH_TILE_STRIDE = SMEM_BATCH_M * (SMEM_BATCH_M + 1);

__global__ void ts088_s2111_batch_full_kernel(const float* __restrict__ init_aa,
                                              float* __restrict__ out_aa,
                                              int batch, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  constexpr int M = SMEM_BATCH_M;
  extern __shared__ float tile[];
  const int tid = threadIdx.x;
  const int col = tid % M;
  const int group = tid / M;
  const int groups = blockDim.x / M;
  float* cells = tile + group * BATCH_TILE_STRIDE;
  for (int b = blockIdx.x * groups + group; b < batch; b += gridDim.x * groups) {
    const float* src = init_aa + static_cast<size_t>(b) * M * M;
    float* dst = out_aa + static_cast<size_t>(b) * M * M;
    float north = src[col];
    cells[col] = north;
    for (int d = 1; d <= 2 * (M - 1); ++d) {
      const float west = __shfl_up_sync(0xffffffffu, north, 1, M);
      const int row = d - col;
      if (row > 0 && row < M) {
        const int offset = row * M + col;
        north = col == 0 ? src[offset]
                         : static_cast<float>(static_cast<double>(west + north) *
                                              (1.0 / 1.9));
        cells[offset] = north;
      }
    }
#pragma unroll
    for (int row = 0; row < M; ++row)
      dst[row * M + col] = cells[row * M + col];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
    return 1;
  }
  const bool is_batch = (cli.impl == "cuda_core_batch");
  if (!is_batch && cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ts088_s2111\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);
  const bool is_smem = (cli.tier == "smem");

  int batch = 1;
  int m = 64;
  if (is_batch) {
    m = SMEM_BATCH_M;
    batch = is_smem ? SMEM_BATCH : 16384;
  } else {
    m = is_smem ? SMEM_SINGLE_M : 512;
  }

  const size_t total_elems = static_cast<size_t>(batch) * m * m;
  std::vector<float> h_init(total_elems);
  for (int b = 0; b < batch; ++b) {
    float* base = h_init.data() + static_cast<size_t>(b) * m * m;
    for (int i = 0; i < m * m; ++i) {
      base[i] = static_cast<float>(((i + b * 3 + 3) % 19) - 9) * 0.25f + 0.125f;
    }
  }

  float *d_init = nullptr, *d_out = nullptr;
  const size_t bytes = total_elems * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_init, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_init, h_init.data(), bytes, cudaMemcpyHostToDevice));
  });

  TimingStats timing;
  double smem_hw_cycles = 0.0;
  int active_sms = 1;
  int blocks = 1;
  int threads = 256;

  if (is_batch) {
    if (is_smem) {
      threads = 512;
      uint64_t* d_cyc = nullptr;
      CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
      auto launch = [&]() {
        ts088_s2111_batch_smem_kernel<<<1, threads>>>(d_init, d_out,
                                                      SMEM_BATCH_REPS, d_cyc);
        CUDA_CHECK(cudaGetLastError());
      };
      timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
      CUDA_CHECK(cudaFree(d_cyc));
    } else {
      threads = (cli.block_size > 0) ? cli.block_size : 256;
      const bool wavefront = threads % 32 == 0 && threads <= 512;
      const int matrices_per_block = wavefront ? threads / SMEM_BATCH_M : threads;
      const size_t lds_bytes = wavefront ?
          matrices_per_block * BATCH_TILE_STRIDE * sizeof(float) : 0;
      blocks = (batch + matrices_per_block - 1) / matrices_per_block;
      if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
      auto launch = [&](uint32_t* hits) {
        if (wavefront) {
          ts088_s2111_batch_full_kernel<<<blocks, threads, lds_bytes>>>(
              d_init, d_out, batch, hits);
        } else {
          ts088_s2111_batch_scalar_kernel<<<blocks, threads>>>(d_init, d_out,
                                                               batch, m, hits);
        }
        CUDA_CHECK(cudaGetLastError());
      };
      SmProbeBuffer probe;
      probe.init(dev.total_sms);
      launch(probe.d_hits);
      CUDA_CHECK(cudaDeviceSynchronize());
      active_sms = probe.count_active_sms(dev.total_sms);
      probe.destroy();
      timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
    }
  } else {
    if (is_smem) {
      threads = (cli.block_size > 0) ? cli.block_size : 64;
      uint64_t* d_cyc = nullptr;
      CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));
      auto launch = [&]() {
        ts088_s2111_single_smem_kernel<<<1, threads>>>(d_init, d_out, m,
                                                       SMEM_SINGLE_REPS, d_cyc);
        CUDA_CHECK(cudaGetLastError());
      };
      timing = tsvc_measure_smem(launch, d_cyc, cli.warmup, cli.iters, smem_hw_cycles);
      CUDA_CHECK(cudaFree(d_cyc));
    } else {
      const int ntiles = (m - 1 + TILE - 1) / TILE;
      threads = TILE;
      blocks = ntiles;
      auto run_wavefront = [&](uint32_t* hits) {
        CUDA_CHECK(cudaMemcpy(d_out, d_init, bytes, cudaMemcpyDeviceToDevice));
        for (int td = 0; td <= 2 * (ntiles - 1); ++td) {
          int tj_min = (td - (ntiles - 1) > 0) ? (td - (ntiles - 1)) : 0;
          int tj_max = (td < ntiles - 1) ? td : (ntiles - 1);
          int nb = tj_max - tj_min + 1;
          ts088_s2111_tile_diag_kernel<<<nb, threads>>>(d_out, m, td, tj_min,
                                                        hits);
        }
        CUDA_CHECK(cudaGetLastError());
      };
      SmProbeBuffer probe;
      probe.init(dev.total_sms);
      run_wavefront(probe.d_hits);
      CUDA_CHECK(cudaDeviceSynchronize());
      active_sms = probe.count_active_sms(dev.total_sms);
      probe.destroy();

      timing = measure_kernel_us([&]() { run_wavefront(nullptr); }, cli.warmup,
                                 cli.iters);
    }
  }

  std::vector<float> h_out(total_elems);
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  if (cli.verify) {
    std::vector<float> ref = h_init;
    for (int b = 0; b < batch; ++b) {
      ts088_s2111_fp32(ref.data() + static_cast<size_t>(b) * m * m, m);
    }
    vs = tsvc_verify_fp32(h_out.data(), ref.data(), ref.size(), 1e-4, 1e-4);
  } else {
    vs.passed = true;
  }

  const uint64_t active_cells = static_cast<uint64_t>(m - 1) * (m - 1);
  const int reps_eff = is_smem ? (is_batch ? SMEM_BATCH_REPS : SMEM_SINGLE_REPS) : 1;
  BenchRecord rec;
  rec.case_id = "ts088_s2111";
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = is_batch
                       ? ("B=" + std::to_string(batch) + ",M=" + std::to_string(m))
                       : ("M=" + std::to_string(m));
  rec.denom_type = "input";
  rec.denom_count = active_cells * static_cast<uint64_t>(batch) * reps_eff;
  rec.flops = static_cast<double>(rec.denom_count) * 2.0;
  rec.bytes_moved = static_cast<double>(rec.denom_count) * 3.0 * sizeof(float);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_batch ? "batch 16x16 wavefront" : "single-matrix 2D wavefront";
  if (is_batch && !is_smem && threads % 32 == 0 && threads <= 512)
    rec.notes = "batch 16x16 half-wave shuffle + LDS row writeback";

  emit_bench_result(dev, rec, cli.json_only);
  CUDA_CHECK(cudaFree(d_init));
  CUDA_CHECK(cudaFree(d_out));
  return vs.passed ? 0 : 1;
}
