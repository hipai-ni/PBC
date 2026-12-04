// ============================================================================
// File: cw23_search_topk.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 23_SearchTopK (INT32):
//         Per-row signed int32 top-k largest selection; ties keep smaller col.
//     Links directly against app/case_world/23_SearchTopK/cw23_SearchTopK.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void SearchTopK(const int32_t* scores, int32_t rows, int32_t cols, int32_t k,
                int32_t* idx_out, int32_t* val_out);
}

static constexpr int CW23_MAX_K = 32;

__global__ void cw23_search_topk_kernel(const int32_t* __restrict__ scores,
                                        int32_t rows, int32_t cols, int32_t k,
                                        int32_t* __restrict__ idx_out,
                                        int32_t* __restrict__ val_out,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int32_t eff_k = (k > cols) ? cols : k;
  if (eff_k <= 0 || rows <= 0 || cols <= 0 || eff_k > CW23_MAX_K) return;

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int32_t r = tid; r < rows; r += stride) {
    const int32_t* row = scores + static_cast<size_t>(r) * cols;
    int32_t top_v[CW23_MAX_K];
    int32_t top_i[CW23_MAX_K];
    int32_t cnt = 0;

    for (int32_t c = 0; c < cols; ++c) {
      int32_t v = row[c];
      if (cnt < eff_k || v > top_v[cnt - 1]) {
        int32_t pos = cnt;
        if (pos == eff_k) {
          pos = eff_k - 1;
        } else {
          ++cnt;
        }
        while (pos > 0 && v > top_v[pos - 1]) {
          top_v[pos] = top_v[pos - 1];
          top_i[pos] = top_i[pos - 1];
          --pos;
        }
        top_v[pos] = v;
        top_i[pos] = c;
      }
    }

    int32_t* oi = idx_out + static_cast<size_t>(r) * eff_k;
    int32_t* ov = val_out + static_cast<size_t>(r) * eff_k;
    for (int32_t t = 0; t < eff_k; ++t) {
      oi[t] = top_i[t];
      ov[t] = top_v[t];
    }
  }
}

static constexpr int SMEM_ROWS = 128;
static constexpr int SMEM_COLS = 64;
static constexpr int SMEM_K = 8;
static constexpr int SMEM_THREADS = 512;  // 128 rows * 4 threads/row
static constexpr int SMEM_REPS = 64;

__device__ __forceinline__ void cw23_cmp_swap(int32_t& va, int32_t& ia,
                                              int32_t& vb, int32_t& ib,
                                              bool desc) {
  bool a_better = (va > vb) || (va == vb && ia < ib);
  if (a_better != desc) {
    int32_t tv = va; va = vb; vb = tv;
    int32_t ti = ia; ia = ib; ib = ti;
  }
}

__global__ void cw23_search_topk_smem_kernel(const int32_t* __restrict__ scores,
                                             int32_t* __restrict__ idx_out,
                                             int32_t* __restrict__ val_out,
                                             int reps,
                                             uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_scores[SMEM_COLS][SMEM_ROWS];
  __shared__ int32_t s_idx[SMEM_K][SMEM_ROWS];
  __shared__ int32_t s_val[SMEM_K][SMEM_ROWS];

  const int tid = threadIdx.x;
  const int row = tid >> 2;
  const int sub = tid & 3;
  for (int c = sub; c < SMEM_COLS; c += 4) {
    s_scores[c][row] = scores[row * SMEM_COLS + c];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    int32_t delta = reps - 1 - rep;
    int32_t v[16];
    int32_t id[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int32_t c = sub * 16 + j;
      v[j] = s_scores[c][row] + delta;
      id[j] = c;
    }
#pragma unroll
    for (int sz = 2; sz <= 16; sz <<= 1) {
#pragma unroll
      for (int st = sz >> 1; st > 0; st >>= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int ixj = i ^ st;
          if (ixj > i) {
            cw23_cmp_swap(v[i], id[i], v[ixj], id[ixj], (i & sz) == 0);
          }
        }
      }
    }
#pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[15 - j] = __shfl_xor_sync(0xffffffffu, v[j], mask);
        id[15 - j] = __shfl_xor_sync(0xffffffffu, id[j], mask);
      }
#pragma unroll
      for (int st = 8; st > 0; st >>= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int ixj = i ^ st;
          if (ixj > i) {
            cw23_cmp_swap(v[i], id[i], v[ixj], id[ixj], true);
          }
        }
      }
    }
    if (sub == 0) {
#pragma unroll
      for (int t = 0; t < SMEM_K; ++t) {
        s_idx[t][row] = id[t];
        s_val[t][row] = v[t];
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  if (sub == 0) {
    for (int32_t t = 0; t < SMEM_K; ++t) {
      idx_out[row * SMEM_K + t] = s_idx[t][row];
      val_out[row * SMEM_K + t] = s_val[t][row];
    }
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int rows_override = -1;
  int cols_override = -1;
  int k_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_override = std::atoi(argv[++i]);
    } else if (arg == "--cols" && i + 1 < argc) {
      cols_override = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw23_search_topk (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t rows = SMEM_ROWS, cols = SMEM_COLS, k = SMEM_K;
    const size_t base_cand = static_cast<size_t>(rows) * cols;
    const size_t out_elems = static_cast<size_t>(rows) * k;
    std::vector<int32_t> h_scores(base_cand), h_idx(out_elems, -1), h_val(out_elems, 0);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < cols; ++c) {
        size_t p = static_cast<size_t>(r) * cols + c;
        h_scores[p] = (r == 1 && c == 0) ? (INT32_MIN + 1024)
                                         : static_cast<int32_t>(((r * 131 + c * 17) % 41) - 20);
      }
    }

    int32_t *d_scores = nullptr, *d_idx = nullptr, *d_val = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = base_cand * sizeof(int32_t);
    const size_t out_bytes = out_elems * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_scores, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_idx, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_val, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw23_search_topk_smem_kernel<<<1, SMEM_THREADS>>>(
          d_scores, d_idx, d_val, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_elems * 2;
    if (cli.verify) {
      std::vector<int32_t> ref_idx(out_elems, -1), ref_val(out_elems, 0);
      SearchTopK(h_scores.data(), rows, cols, k, ref_idx.data(), ref_val.data());
      vs.mode = "full";
      vs.checked_elements = out_elems * 2;
      for (size_t i = 0; i < out_elems; ++i) {
        if (h_idx[i] != ref_idx[i]) ++vs.mismatch_count;
        if (h_val[i] != ref_val[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_cand = static_cast<uint64_t>(base_cand) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw23_search_topk";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "R=" + std::to_string(rows) + ",C=" + std::to_string(cols) +
                     ",K=" + std::to_string(k) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "candidate";
    rec.denom_count = total_cand;
    rec.flops = static_cast<double>(total_cand) * k;
    rec.bytes_moved = (static_cast<double>(in_bytes) + 2.0 * out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident row-wise SearchTopK (transposed 40 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t rows = 2;
  int32_t cols = 6;
  int32_t k = 3;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    rows = 2;
    cols = 6;
    k = 3;
  } else if (cli.tier == "sm1") {
    rows = 2048;
    cols = 64;
    k = 8;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    rows = 65536;
    cols = 64;
    k = 8;
  } else if (cli.tier == "custom") {
    rows = (rows_override > 0) ? rows_override : 4096;
    cols = (cols_override > 0) ? cols_override : 64;
    k = (k_override > 0) ? k_override : 8;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (rows_override > 0) rows = rows_override;
  if (cols_override > 0) cols = cols_override;
  if (k_override > 0) k = k_override;
  if (k > cols) k = cols;
  if (k > CW23_MAX_K) {
    std::fprintf(stderr, "k=%d exceeds CW23_MAX_K=%d\n", k, CW23_MAX_K);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_candidates =
      static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t out_elems = static_cast<size_t>(rows) * static_cast<size_t>(k);

  std::vector<int32_t> h_scores(total_candidates);
  std::vector<int32_t> h_idx(out_elems, -1), h_val(out_elems, 0);

  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t c = 0; c < cols; ++c) {
      size_t p = static_cast<size_t>(r) * cols + c;
      if (r == 1 && c == 0) {
        h_scores[p] = INT32_MIN;
      } else {
        // Deliberately include negative numbers and frequent ties.
        int32_t v = static_cast<int32_t>(((r * 131 + c * 17) % 41) - 20);
        h_scores[p] = v;
      }
    }
  }

  int32_t *d_scores = nullptr, *d_idx = nullptr, *d_val = nullptr;
  const size_t in_bytes = total_candidates * sizeof(int32_t);
  const size_t out_bytes = out_elems * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_scores, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_idx, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_val, out_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (rows < 256) ? ((rows + 31) / 32 * 32) : 256;
  int blocks = (rows + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw23_search_topk_kernel<<<blocks, threads>>>(d_scores, rows, cols, k, d_idx,
                                                 d_val, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_idx.data(), d_idx, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, out_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = out_elems * 2;
  if (cli.verify) {
    const int32_t check_rows = (rows < 64) ? rows : 64;
    const size_t check_out = static_cast<size_t>(check_rows) * static_cast<size_t>(k);
    std::vector<int32_t> ref_idx(check_out, -1), ref_val(check_out, 0);
    SearchTopK(h_scores.data(), check_rows, cols, k, ref_idx.data(), ref_val.data());

    vs.mode = (check_rows == rows) ? "full" : "sampled";
    vs.checked_elements = check_out * 2;
    vs.mismatch_count = 0;
    for (size_t i = 0; i < check_out; ++i) {
      if (h_idx[i] != ref_idx[i]) {
        ++vs.mismatch_count;
        double d = std::fabs(static_cast<double>(h_idx[i]) -
                             static_cast<double>(ref_idx[i]));
        if (d > vs.max_abs_err) vs.max_abs_err = d;
      }
      if (h_val[i] != ref_val[i]) {
        ++vs.mismatch_count;
        double d = std::fabs(static_cast<double>(h_val[i]) -
                             static_cast<double>(ref_val[i]));
        if (d > vs.max_abs_err) vs.max_abs_err = d;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_scores));
  CUDA_CHECK(cudaFree(d_idx));
  CUDA_CHECK(cudaFree(d_val));

  BenchRecord rec;
  rec.case_id = "cw23_search_topk";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "R=" + std::to_string(rows) + ",C=" + std::to_string(cols) +
                   ",K=" + std::to_string(k);
  rec.denom_type = "candidate";
  rec.denom_count = static_cast<uint64_t>(total_candidates);
  rec.flops = static_cast<double>(total_candidates) * static_cast<double>(k);
  rec.bytes_moved = static_cast<double>(in_bytes) + 2.0 * static_cast<double>(out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-row insertion top-k; exact tie-break (smaller col)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
