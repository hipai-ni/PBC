// ============================================================================
// File: backends/gpu_nv/case_world/cw10_spmv.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw10 SpMV (CSR sparse matrix-vector
//     multiply y = A * x in int32 with 32-bit unsigned wrap mul/add).
//     Links directly against app/case_world/10_SpMV/cw10_SpMV.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void SpMV(int32_t nrows, const int32_t* rowptr, const int32_t* colind,
          const int32_t* vals, const int32_t* x, int32_t* y);
}

__global__ void cw10_spmv_kernel(int32_t nrows,
                                 const int32_t* __restrict__ rowptr,
                                 const int32_t* __restrict__ colind,
                                 const int32_t* __restrict__ vals,
                                 const int32_t* __restrict__ x,
                                 int32_t* __restrict__ y, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int32_t row = idx; row < nrows; row += stride) {
    int32_t start = rowptr[row];
    int32_t end = rowptr[row + 1];
    uint32_t sum = 0;
    for (int32_t k = start; k < end; ++k) {
      sum += static_cast<uint32_t>(vals[k]) *
             static_cast<uint32_t>(x[colind[k]]);
    }
    y[row] = static_cast<int32_t>(sum);
  }
}

static constexpr int SMEM_ROWS = 256;
static constexpr int SMEM_NNZ_ROW = 16;
static constexpr int SMEM_MAX_NNZ = SMEM_ROWS * SMEM_NNZ_ROW;  // 4096
static constexpr int SMEM_THREADS = 256;
static constexpr int SMEM_REPS = 128;

__global__ void cw10_spmv_smem_kernel(const int32_t* __restrict__ rowptr,
                                      const int32_t* __restrict__ colind,
                                      const int32_t* __restrict__ vals,
                                      const int32_t* __restrict__ x,
                                      int32_t* __restrict__ y, int32_t nnz,
                                      int reps, uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_rowptr[SMEM_ROWS + 1];
  __shared__ int32_t s_colind[SMEM_MAX_NNZ];
  __shared__ int32_t s_vals[SMEM_MAX_NNZ];
  __shared__ int32_t s_x[SMEM_ROWS];
  __shared__ int32_t s_y[SMEM_ROWS];

  const int tid = threadIdx.x;
  s_rowptr[tid] = rowptr[tid];
  if (tid == 0) s_rowptr[SMEM_ROWS] = rowptr[SMEM_ROWS];
  s_x[tid] = x[tid];
  for (int i = tid; i < nnz; i += SMEM_THREADS) {
    s_colind[i] = colind[i];
    s_vals[i] = vals[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int32_t start = s_rowptr[tid];
  const int32_t end = s_rowptr[tid + 1];

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    uint32_t sum = 0u;
#pragma unroll 4
    for (int32_t k = start; k < end; ++k) {
      sum += static_cast<uint32_t>(s_vals[k]) *
             static_cast<uint32_t>(s_x[s_colind[k]] + delta);
    }
    s_y[tid] = static_cast<int32_t>(sum);
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  y[tid] = s_y[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int nrows_override = -1;
  int nnz_row_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--nrows" && i + 1 < argc) {
      nrows_override = std::atoi(argv[++i]);
    } else if (arg == "--nnz-per-row" && i + 1 < argc) {
      nnz_row_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw10_spmv (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t nrows = SMEM_ROWS, ncols = SMEM_ROWS, nnz_per_row = SMEM_NNZ_ROW;
    std::vector<int32_t> h_rowptr(static_cast<size_t>(nrows) + 1, 0);
    std::vector<int32_t> h_colind, h_vals;
    uint32_t rng = 0xA5A55A5Au;
    for (int32_t r = 0; r < nrows; ++r) {
      h_rowptr[r] = static_cast<int32_t>(h_colind.size());
      if ((r & 15) == 15) continue;
      for (int32_t k = 0; k < nnz_per_row; ++k) {
        rng = rng * 1664525u + 1013904223u;
        int32_t col = static_cast<int32_t>((static_cast<uint32_t>(r) + (rng >> 16)) %
                                           static_cast<uint32_t>(ncols));
        int32_t val = static_cast<int32_t>((rng >> 8) & 0xFFu) - 128;
        if (val == 0) val = 1;
        h_colind.push_back(col);
        h_vals.push_back(val);
      }
    }
    h_rowptr[nrows] = static_cast<int32_t>(h_colind.size());
    int32_t nnz = static_cast<int32_t>(h_colind.size());
    std::vector<int32_t> h_x(ncols), h_y(nrows, 0);
    for (int32_t c = 0; c < ncols; ++c) {
      h_x[c] = (c % 2 == 0) ? ((c & 0xFF) + 1) : -((c & 0xFF) + 1);
    }

    size_t rowptr_bytes = h_rowptr.size() * sizeof(int32_t);
    size_t colind_bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
    size_t vals_bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
    size_t x_bytes = static_cast<size_t>(ncols) * sizeof(int32_t);
    size_t y_bytes = static_cast<size_t>(nrows) * sizeof(int32_t);

    int32_t *d_rowptr = nullptr, *d_colind = nullptr, *d_vals = nullptr, *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rowptr, rowptr_bytes));
    CUDA_CHECK(cudaMalloc(&d_colind, colind_bytes));
    CUDA_CHECK(cudaMalloc(&d_vals, vals_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, y_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), rowptr_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_colind, h_colind.data(), colind_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), vals_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw10_spmv_smem_kernel<<<1, SMEM_THREADS>>>(
          d_rowptr, d_colind, d_vals, d_x, d_y, nnz, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(nrows);
    if (cli.verify) {
      std::vector<int32_t> h_ref(nrows, 0);
      SpMV(nrows, h_rowptr.data(), h_colind.data(), h_vals.data(), h_x.data(), h_ref.data());
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(nrows);
      for (int32_t i = 0; i < nrows; ++i) {
        if (h_y[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_rowptr));
    CUDA_CHECK(cudaFree(d_colind));
    CUDA_CHECK(cudaFree(d_vals));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_nnz = static_cast<uint64_t>(nnz) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw10_spmv";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "R=" + std::to_string(nrows) + ",NNZ=" + std::to_string(nnz) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "nnz";
    rec.denom_count = total_nnz;
    rec.flops = 2.0 * static_cast<double>(total_nnz);
    rec.bytes_moved = (static_cast<double>(rowptr_bytes + colind_bytes + vals_bytes + y_bytes) +
                       static_cast<double>(nnz) * sizeof(int32_t)) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident CSR SpMV (35 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t nrows = 64;
  int32_t nnz_per_row = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    nrows = 64;
    nnz_per_row = 8;
  } else if (cli.tier == "sm1") {
    nrows = 16384;
    nnz_per_row = 16;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    nrows = 262144;
    nnz_per_row = 16;
  } else if (cli.tier == "custom") {
    nrows = (nrows_override > 0) ? nrows_override : 32768;
    nnz_per_row = (nnz_row_override > 0) ? nnz_row_override : 16;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (nrows_override > 0) nrows = nrows_override;
  if (nnz_row_override > 0) nnz_per_row = nnz_row_override;
  int32_t ncols = nrows;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_rowptr(static_cast<size_t>(nrows) + 1, 0);
  std::vector<int32_t> h_colind;
  std::vector<int32_t> h_vals;
  h_colind.reserve(static_cast<size_t>(nrows) * nnz_per_row);
  h_vals.reserve(static_cast<size_t>(nrows) * nnz_per_row);

  uint32_t rng = 0xA5A55A5Au;
  for (int32_t r = 0; r < nrows; ++r) {
    h_rowptr[r] = static_cast<int32_t>(h_colind.size());
    // Leave every 16th row empty to exercise empty-row semantics.
    if ((r & 15) == 15) continue;
    for (int32_t k = 0; k < nnz_per_row; ++k) {
      rng = rng * 1664525u + 1013904223u;
      int32_t col =
          static_cast<int32_t>((static_cast<uint32_t>(r) + (rng >> 16)) %
                               static_cast<uint32_t>(ncols));
      int32_t val = static_cast<int32_t>((rng >> 8) & 0xFFu) - 128;
      if (val == 0) val = 1;
      h_colind.push_back(col);
      h_vals.push_back(val);
    }
  }
  h_rowptr[nrows] = static_cast<int32_t>(h_colind.size());
  uint64_t nnz = static_cast<uint64_t>(h_colind.size());

  std::vector<int32_t> h_x(ncols);
  for (int32_t c = 0; c < ncols; ++c) {
    h_x[c] = (c % 2 == 0) ? ((c & 0xFF) + 1) : -((c & 0xFF) + 1);
  }
  std::vector<int32_t> h_y(nrows, 0);

  size_t rowptr_bytes = h_rowptr.size() * sizeof(int32_t);
  size_t colind_bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
  size_t vals_bytes = static_cast<size_t>(nnz) * sizeof(int32_t);
  size_t x_bytes = static_cast<size_t>(ncols) * sizeof(int32_t);
  size_t y_bytes = static_cast<size_t>(nrows) * sizeof(int32_t);

  int32_t *d_rowptr = nullptr, *d_colind = nullptr, *d_vals = nullptr;
  int32_t *d_x = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rowptr, rowptr_bytes));
  CUDA_CHECK(cudaMalloc(&d_colind, colind_bytes));
  CUDA_CHECK(cudaMalloc(&d_vals, vals_bytes));
  CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, y_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), rowptr_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colind, h_colind.data(), colind_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), vals_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (nrows < 256) ? ((nrows + 31) / 32 * 32) : 256;
  int blocks = (nrows + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw10_spmv_kernel<<<blocks, threads>>>(nrows, d_rowptr, d_colind, d_vals,
                                          d_x, d_y, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(nrows);
  if (cli.verify) {
    std::vector<int32_t> h_ref(nrows, 0);
    SpMV(nrows, h_rowptr.data(), h_colind.data(), h_vals.data(), h_x.data(),
         h_ref.data());
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(nrows);
    for (int32_t i = 0; i < nrows; ++i) {
      if (h_y[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_y[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_rowptr));
  CUDA_CHECK(cudaFree(d_colind));
  CUDA_CHECK(cudaFree(d_vals));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "cw10_spmv";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "R=" + std::to_string(nrows) + ",C=" + std::to_string(ncols) +
                   ",NNZ=" + std::to_string(nnz);
  rec.denom_type = "nnz";
  rec.denom_count = nnz;
  rec.flops = 2.0 * static_cast<double>(nnz);
  rec.bytes_moved = static_cast<double>(rowptr_bytes + colind_bytes +
                                        vals_bytes + y_bytes) +
                    static_cast<double>(nnz) * sizeof(int32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "CSR SpMV (1 thread per row, grid-stride); int32 wrap mul/add";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
