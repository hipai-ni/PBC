// ============================================================================
// File: backends/gpu_nv/case_world/cw11_spmm.cu
// Description:
//     CUDA/HIP benchmark for Case World 11 SpMM:
//         CSR sparse A (m x k) * dense B (k x n) -> C (m x n) in int32 (32-bit wrap).
//     Links directly against app/case_world/11_SpMM/cw11_SpMM.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void SpMM(int32_t m, int32_t n, const int32_t* rowptr, const int32_t* colind,
          const int32_t* vals, const int32_t* B, int32_t* C);
}

__global__ void cw11_spmm_kernel(int32_t m, int32_t n,
                                 const int32_t* __restrict__ rowptr,
                                 const int32_t* __restrict__ colind,
                                 const int32_t* __restrict__ vals,
                                 const int32_t* __restrict__ B,
                                 int32_t* __restrict__ C,
                                 uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t out_idx = idx; out_idx < total; out_idx += stride) {
    int32_t i = static_cast<int32_t>(out_idx / n);
    int32_t j = static_cast<int32_t>(out_idx % n);
    int32_t row_start = rowptr[i];
    int32_t row_end = rowptr[i + 1];
    uint32_t acc = 0u;
    for (int32_t p = row_start; p < row_end; ++p) {
      int32_t col = colind[p];
      uint32_t a = static_cast<uint32_t>(vals[p]);
      uint32_t b = static_cast<uint32_t>(B[static_cast<int64_t>(col) * n + j]);
      acc += a * b;
    }
    C[out_idx] = static_cast<int32_t>(acc);
  }
}

static constexpr int SMEM_M = 64;
static constexpr int SMEM_K = 64;
static constexpr int SMEM_N = 32;
static constexpr int SMEM_NNZ_ROW = 8;
static constexpr int SMEM_NNZ = SMEM_M * SMEM_NNZ_ROW;  // 512
static constexpr int SMEM_THREADS = 256;
static constexpr int SMEM_REPS = 128;

__global__ void cw11_spmm_smem_kernel(const int32_t* __restrict__ rowptr,
                                      const int32_t* __restrict__ colind,
                                      const int32_t* __restrict__ vals,
                                      const int32_t* __restrict__ B,
                                      int32_t* __restrict__ C, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_rowptr[SMEM_M + 1];
  __shared__ int32_t s_colind[SMEM_NNZ];
  __shared__ int32_t s_vals[SMEM_NNZ];
  __shared__ int32_t s_B[SMEM_K * SMEM_N];
  __shared__ int32_t s_C[SMEM_M * SMEM_N];

  const int tid = threadIdx.x;
  if (tid <= SMEM_M) s_rowptr[tid] = rowptr[tid];
  for (int i = tid; i < SMEM_NNZ; i += SMEM_THREADS) {
    s_colind[i] = colind[i];
    s_vals[i] = vals[i];
  }
  for (int i = tid; i < SMEM_K * SMEM_N; i += SMEM_THREADS) s_B[i] = B[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    for (int out_idx = tid; out_idx < SMEM_M * SMEM_N; out_idx += SMEM_THREADS) {
      const int i = out_idx >> 5;
      const int j = out_idx & 31;
      int32_t row_start = s_rowptr[i];
      int32_t row_end = s_rowptr[i + 1];
      uint32_t acc = 0u;
#pragma unroll 4
      for (int32_t p = row_start; p < row_end; ++p) {
        int32_t col = s_colind[p];
        uint32_t a = static_cast<uint32_t>(s_vals[p]);
        uint32_t b = static_cast<uint32_t>(s_B[col * SMEM_N + j] + delta);
        acc += a * b;
      }
      s_C[out_idx] = static_cast<int32_t>(acc);
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_M * SMEM_N; i += SMEM_THREADS) C[i] = s_C[i];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int m_override = -1;
  int k_override = -1;
  int n_override = -1;
  int nnz_row_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m_override = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--nnz-per-row" && i + 1 < argc) {
      nnz_row_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw11_spmm (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t m = SMEM_M, k = SMEM_K, n = SMEM_N, nnz_per_row = SMEM_NNZ_ROW;
    const int32_t nnz = SMEM_NNZ;
    std::vector<int32_t> h_rowptr(static_cast<size_t>(m) + 1, 0);
    std::vector<int32_t> h_colind(nnz, 0), h_vals(nnz, 0);
    std::vector<int32_t> h_B(static_cast<size_t>(k) * n, 0), h_C(static_cast<size_t>(m) * n, 0);
    const int32_t col_step = k / nnz_per_row;
    for (int32_t i = 0; i < m; ++i) {
      h_rowptr[i] = i * nnz_per_row;
      int32_t base = (i * 13) % k;
      for (int32_t t = 0; t < nnz_per_row; ++t) {
        int32_t p = i * nnz_per_row + t;
        h_colind[p] = (base + t * col_step) % k;
        int32_t v = ((i * 7 + t * 11) % 31) - 15;
        if (v == 0) v = 3;
        if ((p & 63) == 0) v = static_cast<int32_t>(0x10000001u + static_cast<uint32_t>(p));
        h_vals[p] = v;
      }
    }
    h_rowptr[m] = nnz;
    for (int32_t r = 0; r < k; ++r) {
      for (int32_t c = 0; c < n; ++c) {
        h_B[static_cast<size_t>(r) * n + c] = ((r * 5 - c * 3 + 7) % 29) - 14;
      }
    }

    size_t rowptr_bytes = h_rowptr.size() * sizeof(int32_t);
    size_t colind_bytes = h_colind.size() * sizeof(int32_t);
    size_t vals_bytes = h_vals.size() * sizeof(int32_t);
    size_t B_bytes = h_B.size() * sizeof(int32_t);
    size_t C_bytes = h_C.size() * sizeof(int32_t);

    int32_t *d_rowptr = nullptr, *d_colind = nullptr, *d_vals = nullptr, *d_B = nullptr, *d_C = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rowptr, rowptr_bytes));
    CUDA_CHECK(cudaMalloc(&d_colind, colind_bytes));
    CUDA_CHECK(cudaMalloc(&d_vals, vals_bytes));
    CUDA_CHECK(cudaMalloc(&d_B, B_bytes));
    CUDA_CHECK(cudaMalloc(&d_C, C_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), rowptr_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_colind, h_colind.data(), colind_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), vals_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), B_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw11_spmm_smem_kernel<<<1, SMEM_THREADS>>>(
          d_rowptr, d_colind, d_vals, d_B, d_C, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, C_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = h_C.size();
    if (cli.verify) {
      std::vector<int32_t> h_ref(h_C.size(), 0);
      SpMM(m, n, h_rowptr.data(), h_colind.data(), h_vals.data(), h_B.data(), h_ref.data());
      vs.mode = "full";
      vs.checked_elements = h_C.size();
      for (size_t i = 0; i < h_C.size(); ++i) {
        if (h_C[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_rowptr));
    CUDA_CHECK(cudaFree(d_colind));
    CUDA_CHECK(cudaFree(d_vals));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t mac_count = static_cast<uint64_t>(nnz) * n * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw11_spmm";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "M=" + std::to_string(m) + ",K=" + std::to_string(k) +
                     ",N=" + std::to_string(n) + ",NNZ=" + std::to_string(nnz) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "MAC";
    rec.denom_count = mac_count;
    rec.flops = 2.0 * static_cast<double>(mac_count);
    rec.bytes_moved = static_cast<double>(rowptr_bytes + colind_bytes + vals_bytes +
                                          B_bytes + C_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident CSR SpMM INT32 (20.3 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t m = 64, k = 64, n = 32, nnz_per_row = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    m = 64;
    k = 64;
    n = 32;
    nnz_per_row = 8;
  } else if (cli.tier == "sm1") {
    m = 512;
    k = 512;
    n = 64;
    nnz_per_row = 16;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    m = 4096;
    k = 4096;
    n = 128;
    nnz_per_row = 32;
  } else if (cli.tier == "custom") {
    m = 1024;
    k = 1024;
    n = 64;
    nnz_per_row = 16;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (m_override > 0) m = m_override;
  if (k_override > 0) k = k_override;
  if (n_override > 0) n = n_override;
  if (nnz_row_override > 0) nnz_per_row = nnz_row_override;
  if (nnz_per_row > k) nnz_per_row = k;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int32_t nnz = m * nnz_per_row;
  std::vector<int32_t> h_rowptr(static_cast<size_t>(m) + 1, 0);
  std::vector<int32_t> h_colind(static_cast<size_t>(nnz), 0);
  std::vector<int32_t> h_vals(static_cast<size_t>(nnz), 0);
  std::vector<int32_t> h_B(static_cast<size_t>(k) * static_cast<size_t>(n), 0);
  std::vector<int32_t> h_C(static_cast<size_t>(m) * static_cast<size_t>(n), 0);

  const int32_t col_step = (k > nnz_per_row) ? (k / nnz_per_row) : 1;
  for (int32_t i = 0; i < m; ++i) {
    h_rowptr[i] = i * nnz_per_row;
    int32_t base = (i * 13) % k;
    for (int32_t t = 0; t < nnz_per_row; ++t) {
      int32_t p = i * nnz_per_row + t;
      h_colind[p] = (base + t * col_step) % k;
      int32_t v = ((i * 7 + t * 11) % 31) - 15;
      if (v == 0) v = 3;
      if ((p & 63) == 0) {
        v = static_cast<int32_t>(0x10000001u + static_cast<uint32_t>(p));
      }
      h_vals[p] = v;
    }
  }
  h_rowptr[m] = nnz;

  for (int32_t r = 0; r < k; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      int32_t v = ((r * 5 - c * 3 + 7) % 29) - 14;
      h_B[static_cast<size_t>(r) * n + c] = v;
    }
  }

  int32_t *d_rowptr = nullptr, *d_colind = nullptr, *d_vals = nullptr;
  int32_t *d_B = nullptr, *d_C = nullptr;
  const size_t rowptr_bytes = h_rowptr.size() * sizeof(int32_t);
  const size_t colind_bytes = h_colind.size() * sizeof(int32_t);
  const size_t vals_bytes = h_vals.size() * sizeof(int32_t);
  const size_t B_bytes = h_B.size() * sizeof(int32_t);
  const size_t C_bytes = h_C.size() * sizeof(int32_t);

  CUDA_CHECK(cudaMalloc(&d_rowptr, rowptr_bytes));
  CUDA_CHECK(cudaMalloc(&d_colind, colind_bytes));
  CUDA_CHECK(cudaMalloc(&d_vals, vals_bytes));
  CUDA_CHECK(cudaMalloc(&d_B, B_bytes));
  CUDA_CHECK(cudaMalloc(&d_C, C_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_rowptr, h_rowptr.data(), rowptr_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colind, h_colind.data(), colind_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), vals_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), B_bytes, cudaMemcpyHostToDevice));
  });

  const int64_t work_items = static_cast<int64_t>(m) * static_cast<int64_t>(n);
  const int threads = (work_items < 256)
                          ? static_cast<int>(((work_items + 31) / 32) * 32)
                          : 256;
  int blocks = static_cast<int>((work_items + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw11_spmm_kernel<<<blocks, threads>>>(m, n, d_rowptr, d_colind, d_vals,
                                          d_B, d_C, sm_hits);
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
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, C_bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = h_C.size();
  if (cli.verify) {
    const int32_t check_rows = (m > 256) ? 256 : m;
    const size_t check_elems = static_cast<size_t>(check_rows) * static_cast<size_t>(n);
    std::vector<int32_t> h_ref(check_elems, 0);
    SpMM(check_rows, n, h_rowptr.data(), h_colind.data(), h_vals.data(),
         h_B.data(), h_ref.data());
    vs.mode = (check_rows == m) ? "full" : "sampled";
    vs.checked_elements = check_elems;
    vs.mismatch_count = 0;
    for (size_t i = 0; i < check_elems; ++i) {
      if (h_C[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_C[i]) -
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
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  const uint64_t mac_count =
      static_cast<uint64_t>(nnz) * static_cast<uint64_t>(n);

  BenchRecord rec;
  rec.case_id = "cw11_spmm";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "M=" + std::to_string(m) + ",K=" + std::to_string(k) +
                   ",N=" + std::to_string(n) + ",NNZ=" + std::to_string(nnz);
  rec.denom_type = "MAC";
  rec.denom_count = mac_count;
  rec.flops = 2.0 * static_cast<double>(mac_count);
  rec.bytes_moved = static_cast<double>(rowptr_bytes + colind_bytes +
                                        vals_bytes + B_bytes + C_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "CSR SpMM INT32 wrap; coalesced row-major output grid-stride";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
