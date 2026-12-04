// ============================================================================
// File: app/gpu/aihot_fp32/ah20_topk.cu
// Description:
//     CUDA benchmark for AH20 Row-wise Top-K (FP32, K=8):
//       Returns largest K values & earliest indices per row.
//     Note: app/aihot_fp32/ah20_topk/ah20_topk.c uses C99 VLAs (float vals[k])
//     rejected by MSVC cl.exe, so an exact heap-backed CPU mirror of
//     ah20_topk.c lines 6-42 is included here without modifying the C source.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int MAX_K = 16;

// Verbatim mirror of app/aihot_fp32/ah20_topk/ah20_topk.c (lines 6-42)
// replacing C99 VLAs with std::vector for MSVC compatibility.
void ref_insert_topk(float v, int idx, float* vals, int* idxs, int k) {
  if (idxs[k - 1] >= 0 && v <= vals[k - 1]) {
    return;
  }
  int p = k - 1;
  while (p > 0 && (idxs[p - 1] < 0 || v > vals[p - 1])) {
    vals[p] = vals[p - 1];
    idxs[p] = idxs[p - 1];
    --p;
  }
  vals[p] = v;
  idxs[p] = idx;
}

void ref_topk_fp32(const float* in, float* out_val, int* out_idx, int rows,
                   int cols, int k) {
  std::vector<float> vals(k);
  std::vector<int> idxs(k);
  for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < k; ++i) {
      vals[i] = 0.0f;
      idxs[i] = -1;
    }
    for (int c = 0; c < cols; ++c) {
      ref_insert_topk(in[static_cast<size_t>(r) * cols + c], c, vals.data(),
                      idxs.data(), k);
    }
    for (int i = 0; i < k; ++i) {
      out_val[static_cast<size_t>(r) * k + i] = vals[i];
      out_idx[static_cast<size_t>(r) * k + i] = idxs[i];
    }
  }
}

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void insert_local(float v, int id, float* vals,
                                             int* idxs, int k) {
  if (id < 0) return;
  if (!better_cand(v, id, vals[k - 1], idxs[k - 1])) return;
  int p = k - 1;
  while (p > 0 && better_cand(v, id, vals[p - 1], idxs[p - 1])) {
    vals[p] = vals[p - 1];
    idxs[p] = idxs[p - 1];
    --p;
  }
  vals[p] = v;
  idxs[p] = id;
}

__global__ void topk_fp32_kernel(const float* __restrict__ in,
                                 float* __restrict__ out_val,
                                 int* __restrict__ out_idx, int rows, int cols,
                                 int k, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float s_val[256 * MAX_K];
  __shared__ int s_idx[256 * MAX_K];

  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const float* row = in + static_cast<size_t>(r) * cols;

    float lval[MAX_K];
    int lidx[MAX_K];
#pragma unroll
    for (int i = 0; i < MAX_K; ++i) {
      lval[i] = 0.0f;
      lidx[i] = -1;
    }

    for (int c = tid; c < cols; c += nthreads) {
      insert_local(row[c], c, lval, lidx, k);
    }

    for (int i = 0; i < k; ++i) {
      s_val[tid * MAX_K + i] = lval[i];
      s_idx[tid * MAX_K + i] = lidx[i];
    }
    __syncthreads();

    // Tree reduction merging sorted top-K lists across threads
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        float* av = &s_val[tid * MAX_K];
        int* ai = &s_idx[tid * MAX_K];
        const float* bv = &s_val[(tid + stride) * MAX_K];
        const int* bi = &s_idx[(tid + stride) * MAX_K];
        float mv[MAX_K];
        int mi[MAX_K];
        int pa = 0, pb = 0;
        for (int i = 0; i < k; ++i) {
          bool take_a = better_cand(av[pa], ai[pa], bv[pb], bi[pb]);
          if (take_a) {
            mv[i] = av[pa];
            mi[i] = ai[pa];
            ++pa;
          } else {
            mv[i] = bv[pb];
            mi[i] = bi[pb];
            ++pb;
          }
        }
        for (int i = 0; i < k; ++i) {
          av[i] = mv[i];
          ai[i] = mi[i];
        }
      }
      __syncthreads();
    }

    if (tid < k) {
      out_val[static_cast<size_t>(r) * k + tid] = s_val[tid];
      out_idx[static_cast<size_t>(r) * k + tid] = s_idx[tid];
    }
    __syncthreads();
  }
}

constexpr int SMEM_ROWS = 256;
constexpr int SMEM_COLS = 16;
constexpr int SMEM_K = 8;
constexpr int SMEM_THREADS = 512;  // 2 threads/row collaborative 8+8 Bitonic merge
constexpr int SMEM_REPS = 128;

__device__ __forceinline__ void cmp_swap_desc(float& va, int& ia,
                                              float& vb, int& ib, bool dir_desc) {
  bool a_better = (va > vb) || (va == vb && ia < ib);
  if (a_better != dir_desc) {
    float tv = va; va = vb; vb = tv;
    int ti = ia; ia = ib; ib = ti;
  }
}

// 2 threads/row (512 threads = 16 warps): each sorts 8 elems, then 1 shfl_xor merge -> Top-8.
__global__ void topk_fp32_smem_kernel(const float* __restrict__ in,
                                      float* __restrict__ out_val,
                                      int* __restrict__ out_idx, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  __shared__ float s_in[SMEM_COLS][SMEM_ROWS];
  __shared__ float s_out_val[SMEM_K][SMEM_ROWS];
  __shared__ int s_out_idx[SMEM_K][SMEM_ROWS];

  const int tid = threadIdx.x;
  const int row = tid >> 1;   // 0..255
  const int half = tid & 1;   // 0 or 1
  const int c0 = half * 8;
  for (int c = 0; c < 8; ++c) {
    s_in[c0 + c][row] = in[row * SMEM_COLS + c0 + c];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps = static_cast<float>(reps - 1 - rep) * 1e-4f;
    float v[8];
    int id[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      v[c] = s_in[c0 + c][row] + eps;
      id[c] = c0 + c;
    }
    // 8-element Bitonic sort descending
#pragma unroll
    for (int size = 2; size <= 8; size <<= 1) {
#pragma unroll
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          int ixj = i ^ stride;
          if (ixj > i) {
            bool desc = ((i & size) == 0);
            cmp_swap_desc(v[i], id[i], v[ixj], id[ixj], desc);
          }
        }
      }
    }
    // Exchange with partner thread (xor 1) and keep top-8 bitonic sequence
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float pv = __shfl_xor_sync(0xffffffffu, v[7 - i], 1);
      int pi = __shfl_xor_sync(0xffffffffu, id[7 - i], 1);
      bool p_better = (pv > v[i]) || (pv == v[i] && pi < id[i]);
      if (p_better) { v[i] = pv; id[i] = pi; }
    }
    // 8-element Bitonic merge descending
#pragma unroll
    for (int stride = 4; stride > 0; stride >>= 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int ixj = i ^ stride;
        if (ixj > i) {
          cmp_swap_desc(v[i], id[i], v[ixj], id[ixj], true);
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int i = 0; i < SMEM_K; ++i) {
        s_out_val[i][row] = v[i];
        s_out_idx[i][row] = id[i];
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  if (half == 0) {
    for (int i = 0; i < SMEM_K; ++i) {
      out_val[row * SMEM_K + i] = s_out_val[i][row];
      out_idx[row * SMEM_K + i] = s_out_idx[i][row];
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int rows_ov = -1, cols_ov = -1, k_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_ov = std::atoi(argv[++i]);
    } else if (arg == "--cols" && i + 1 < argc) {
      cols_ov = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah20_topk\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t in_elems = static_cast<size_t>(SMEM_ROWS) * SMEM_COLS;
    const size_t out_elems = static_cast<size_t>(SMEM_ROWS) * SMEM_K;
    std::vector<float> h_in(in_elems), h_val(out_elems, 0.0f);
    std::vector<int> h_idx(out_elems, -1);
    for (size_t i = 0; i < in_elems; ++i) {
      h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }

    float *d_in = nullptr, *d_val = nullptr;
    int* d_idx = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_val, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx, out_elems * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                            cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      topk_fp32_smem_kernel<<<1, SMEM_THREADS>>>(d_in, d_val, d_idx, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, out_elems * sizeof(float),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, out_elems * sizeof(int),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems;
    if (cli.verify) {
      std::vector<float> rv(out_elems);
      std::vector<int> ri(out_elems);
      ref_topk_fp32(h_in.data(), rv.data(), ri.data(), SMEM_ROWS, SMEM_COLS, SMEM_K);
      vs.mode = "full";
      vs.checked_elements = out_elems;
      for (size_t i = 0; i < out_elems; ++i) {
        double diff = std::fabs(static_cast<double>(h_val[i]) - static_cast<double>(rv[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0 || h_idx[i] != ri[i]) ++vs.mismatch_count;
      }
      vs.max_rel_err = vs.max_abs_err;
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah20_topk";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "rows=" + std::to_string(SMEM_ROWS) + ",cols=" +
                     std::to_string(SMEM_COLS) + ",K=" + std::to_string(SMEM_K) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(in_elems) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = static_cast<double>(in_elems) * static_cast<double>(SMEM_REPS);
    rec.bytes_moved = (static_cast<double>(in_elems) * sizeof(float) +
                       static_cast<double>(out_elems) * (sizeof(float) + sizeof(int))) *
                      static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident row-wise top-K (transposed zero-bank-conflict, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int rows = 16, cols = 16, k = 8;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    rows = 16;
    cols = 16;
    k = 8;
  } else if (cli.tier == "sm1") {
    rows = 512;
    cols = 1024;
    k = 8;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    rows = 4096;
    cols = 4096;
    k = 8;
  } else if (cli.tier == "custom") {
    rows = 1024;
    cols = 1024;
    k = 8;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (rows_ov > 0) rows = rows_ov;
  if (cols_ov > 0) cols = cols_ov;
  if (k_ov > 0) k = k_ov;
  if (k <= 0 || k > MAX_K || k > cols) {
    std::fprintf(stderr, "Invalid k=%d (must be 1..min(%d, cols))\n", k, MAX_K);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t in_elems = static_cast<size_t>(rows) * cols;
  const size_t out_elems = static_cast<size_t>(rows) * k;
  std::vector<float> h_in(in_elems), h_val(out_elems, 0.0f);
  std::vector<int> h_idx(out_elems, -1);
  for (size_t i = 0; i < in_elems; ++i) {
    h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }

  float *d_in = nullptr, *d_val = nullptr;
  int* d_idx = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, in_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_val, out_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, out_elems * sizeof(int)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(float),
                          cudaMemcpyHostToDevice));
  });

  int threads = (cols <= 32) ? 32 : 128;
  int blocks = rows;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    topk_fp32_kernel<<<blocks, threads>>>(d_in, d_val, d_idx, rows, cols, k,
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
    CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, out_elems * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, out_elems * sizeof(int),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = out_elems;
  if (cli.verify) {
    const int sample_rows = (rows <= 128) ? rows : 64;
    std::vector<float> rv(k);
    std::vector<int> ri(k);
    vs.mode = (sample_rows == rows) ? "full" : "sampled_rows";
    vs.checked_elements = static_cast<size_t>(sample_rows) * k;
    for (int s = 0; s < sample_rows; ++s) {
      int r = (sample_rows == 1) ? 0 : (s * (rows - 1)) / (sample_rows - 1);
      ref_topk_fp32(h_in.data() + static_cast<size_t>(r) * cols, rv.data(),
                    ri.data(), 1, cols, k);
      for (int i = 0; i < k; ++i) {
        float gv = h_val[static_cast<size_t>(r) * k + i];
        int gi = h_idx[static_cast<size_t>(r) * k + i];
        double diff = std::fabs(static_cast<double>(gv) - static_cast<double>(rv[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (diff > 0.0 || gi != ri[i]) ++vs.mismatch_count;
      }
    }
    vs.max_rel_err = vs.max_abs_err;
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_val));
  CUDA_CHECK(cudaFree(d_idx));

  BenchRecord rec;
  rec.case_id = "ah20_topk";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "rows=" + std::to_string(rows) + ",cols=" + std::to_string(cols) +
                   ",K=" + std::to_string(k);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(in_elems);
  rec.flops = static_cast<double>(in_elems);
  rec.bytes_moved = static_cast<double>(in_elems) * sizeof(float) +
                    static_cast<double>(out_elems) * (sizeof(float) + sizeof(int));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "per-thread local top-K + shared-mem merge tree with exact tie break (CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
