// ============================================================================
// File: backends/gpu_nv/case_world/cw05_topk.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw05 topk (signed int32 top-k largest
//     selection, descending output, ties keep smaller index, matching method=0).
//     Links directly against app/case_world/05_topk/cw05_topk.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void topk(const int32_t* x, int32_t n, int32_t k, int32_t method,
          int32_t* idx_out, int32_t* val_out);
}

static constexpr int32_t kMaxK = 32;

__device__ __forceinline__ bool topk_better(int32_t v1, int32_t i1, int32_t v2,
                                            int32_t i2) {
  return (v1 > v2) || (v1 == v2 && i1 < i2);
}

__global__ void cw05_topk_kernel(const int32_t* __restrict__ x, int32_t n,
                                 int32_t k, int batch,
                                 int32_t* __restrict__ idx_out,
                                 int32_t* __restrict__ val_out,
                                 uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  int32_t eff_k = (k > n) ? n : k;
  if (eff_k <= 0 || n <= 0) return;

  for (int b = tid; b < batch; b += stride) {
    const int32_t* src = x + static_cast<size_t>(b) * static_cast<size_t>(n);
    int32_t bv[kMaxK];
    int32_t bi[kMaxK];
    int32_t cnt = 0;

    for (int32_t i = 0; i < n; ++i) {
      int32_t v = src[i];
      if (cnt < eff_k) {
        int32_t pos = cnt++;
        while (pos > 0 && topk_better(v, i, bv[pos - 1], bi[pos - 1])) {
          bv[pos] = bv[pos - 1];
          bi[pos] = bi[pos - 1];
          --pos;
        }
        bv[pos] = v;
        bi[pos] = i;
      } else if (topk_better(v, i, bv[eff_k - 1], bi[eff_k - 1])) {
        int32_t pos = eff_k - 1;
        while (pos > 0 && topk_better(v, i, bv[pos - 1], bi[pos - 1])) {
          bv[pos] = bv[pos - 1];
          bi[pos] = bi[pos - 1];
          --pos;
        }
        bv[pos] = v;
        bi[pos] = i;
      }
    }

    int32_t* dst_i =
        idx_out + static_cast<size_t>(b) * static_cast<size_t>(eff_k);
    int32_t* dst_v =
        val_out + static_cast<size_t>(b) * static_cast<size_t>(eff_k);
    for (int32_t t = 0; t < eff_k; ++t) {
      dst_i[t] = bi[t];
      dst_v[t] = bv[t];
    }
  }
}

static constexpr int SMEM_BATCH = 128;
static constexpr int SMEM_N = 64;
static constexpr int SMEM_K = 8;
static constexpr int SMEM_THREADS = 512;  // 128 rows * 4 threads/row
static constexpr int SMEM_REPS = 64;

__device__ __forceinline__ void cw05_cmp_swap(int32_t& va, int32_t& ia,
                                              int32_t& vb, int32_t& ib,
                                              bool desc) {
  bool a_better = (va > vb) || (va == vb && ia < ib);
  if (a_better != desc) {
    int32_t tv = va; va = vb; vb = tv;
    int32_t ti = ia; ia = ib; ib = ti;
  }
}

__global__ void cw05_topk_smem_kernel(const int32_t* __restrict__ x,
                                      int32_t* __restrict__ idx_out,
                                      int32_t* __restrict__ val_out, int reps,
                                      uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_x[SMEM_N][SMEM_BATCH];
  __shared__ int32_t s_idx[SMEM_K][SMEM_BATCH];
  __shared__ int32_t s_val[SMEM_K][SMEM_BATCH];

  const int tid = threadIdx.x;
  const int row = tid >> 2;   // 0..127
  const int sub = tid & 3;    // 0..3 (each handles 16 elements)
  for (int i = sub; i < SMEM_N; i += 4) {
    s_x[i][row] = x[row * SMEM_N + i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    int32_t v[16];
    int32_t id[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int32_t c = sub * 16 + j;
      v[j] = s_x[c][row] + delta;
      id[j] = c;
    }
    // 16-element Bitonic sort descending
#pragma unroll
    for (int sz = 2; sz <= 16; sz <<= 1) {
#pragma unroll
      for (int st = sz >> 1; st > 0; st >>= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int ixj = i ^ st;
          if (ixj > i) {
            cw05_cmp_swap(v[i], id[i], v[ixj], id[ixj], (i & sz) == 0);
          }
        }
      }
    }
    // 2 rounds of Warp Shuffle Bitonic merge across the 4 threads per row
#pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[15 - j] = __shfl_xor_sync(0xffffffffu, v[j], mask);
        id[15 - j] = __shfl_xor_sync(0xffffffffu, id[j], mask);
      }
      // Bitonic merge 16 -> top 8 descending
#pragma unroll
      for (int st = 8; st > 0; st >>= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int ixj = i ^ st;
          if (ixj > i) {
            cw05_cmp_swap(v[i], id[i], v[ixj], id[ixj], true);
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
  int n_override = -1;
  int k_override = -1;
  int batch_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_override = std::atoi(argv[++i]);
    } else if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw05_topk (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = SMEM_BATCH, n = SMEM_N, k = SMEM_K;
    const size_t base_items = static_cast<size_t>(batch) * n;
    const size_t base_out = static_cast<size_t>(batch) * k;
    std::vector<int32_t> h_x(base_items), h_idx(base_out, 0), h_val(base_out, 0);
    for (int b = 0; b < batch; ++b) {
      uint32_t s = 0x9E3779B9u ^ (static_cast<uint32_t>(b) * 2654435761u);
      int32_t* row = h_x.data() + static_cast<size_t>(b) * n;
      for (int32_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        row[i] = static_cast<int32_t>((s >> 16) % 257u) - 128;
      }
    }

    size_t in_bytes = base_items * sizeof(int32_t);
    size_t out_bytes = base_out * sizeof(int32_t);
    int32_t *d_x = nullptr, *d_idx = nullptr, *d_val = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_idx, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_val, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw05_topk_smem_kernel<<<1, SMEM_THREADS>>>(d_x, d_idx, d_val, SMEM_REPS, d_cyc);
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
    vs.total_elements = base_out * 2;
    if (cli.verify) {
      vs.mode = "full";
      vs.checked_elements = base_out * 2;
      std::vector<int32_t> ref_idx(k), ref_val(k);
      for (int b = 0; b < batch; ++b) {
        topk(h_x.data() + static_cast<size_t>(b) * n, n, k, 0, ref_idx.data(), ref_val.data());
        const int32_t* got_i = h_idx.data() + static_cast<size_t>(b) * k;
        const int32_t* got_v = h_val.data() + static_cast<size_t>(b) * k;
        for (int32_t t = 0; t < k; ++t) {
          if (got_i[t] != ref_idx[t]) ++vs.mismatch_count;
          if (got_v[t] != ref_val[t]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_items = static_cast<uint64_t>(base_items) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw05_topk";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",K=" + std::to_string(k) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "item";
    rec.denom_count = total_items;
    rec.flops = static_cast<double>(total_items) * k;
    rec.bytes_moved = static_cast<double>(in_bytes + 2 * out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident int32 top-k (transposed zero-bank-conflict, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 64;
  int32_t k = 8;
  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
    k = 8;
    batch = 1;
  } else if (cli.tier == "sm1") {
    n = 64;
    k = 8;
    batch = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 64;
    k = 8;
    batch = 65536;
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : 64;
    k = (k_override > 0) ? k_override : 8;
    batch = (batch_override > 0) ? batch_override : 4096;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (k_override > 0) k = k_override;
  if (batch_override > 0) batch = batch_override;
  if (k > n) k = n;
  if (k > kMaxK) {
    std::fprintf(stderr, "Unsupported --k %d (max %d)\n", k, kMaxK);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  uint64_t total_items =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(n);
  uint64_t total_out =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(k);

  std::vector<int32_t> h_x(static_cast<size_t>(total_items));
  std::vector<int32_t> h_idx(static_cast<size_t>(total_out), 0);
  std::vector<int32_t> h_val(static_cast<size_t>(total_out), 0);

  for (int b = 0; b < batch; ++b) {
    uint32_t s = 0x9E3779B9u ^ (static_cast<uint32_t>(b) * 2654435761u);
    int32_t* row = h_x.data() + static_cast<size_t>(b) * n;
    for (int32_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      // Keep moderate range with deliberate ties and signed values.
      row[i] = static_cast<int32_t>((s >> 16) % 257u) - 128;
    }
    if (b == 0 && n >= 10) {
      row[0] = -10;
      row[2] = INT32_MIN;
      row[3] = 12;
      row[6] = INT32_MAX;
      row[8] = 12;
    }
  }

  size_t in_bytes = static_cast<size_t>(total_items) * sizeof(int32_t);
  size_t out_bytes = static_cast<size_t>(total_out) * sizeof(int32_t);

  int32_t *d_x = nullptr, *d_idx = nullptr, *d_val = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_idx, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_val, out_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw05_topk_kernel<<<blocks, threads>>>(d_x, n, k, batch, d_idx, d_val,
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
    CUDA_CHECK(
        cudaMemcpy(h_idx.data(), d_idx, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_val.data(), d_val, out_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(total_out) * 2;
  if (cli.verify) {
    int check_batch = (batch < 64) ? batch : 64;
    vs.mode = (check_batch == batch) ? "full" : "sampled_first_64";
    vs.checked_elements =
        static_cast<size_t>(check_batch) * static_cast<size_t>(k) * 2;
    std::vector<int32_t> ref_idx(k), ref_val(k);
    for (int b = 0; b < check_batch; ++b) {
      topk(h_x.data() + static_cast<size_t>(b) * n, n, k, 0, ref_idx.data(),
           ref_val.data());
      const int32_t* got_i = h_idx.data() + static_cast<size_t>(b) * k;
      const int32_t* got_v = h_val.data() + static_cast<size_t>(b) * k;
      for (int32_t t = 0; t < k; ++t) {
        if (got_i[t] != ref_idx[t]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got_i[t]) -
                                  static_cast<double>(ref_idx[t]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
        if (got_v[t] != ref_val[t]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got_v[t]) -
                                  static_cast<double>(ref_val[t]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_idx));
  CUDA_CHECK(cudaFree(d_val));

  BenchRecord rec;
  rec.case_id = "cw05_topk";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                   ",K=" + std::to_string(k);
  rec.denom_type = "item";
  rec.denom_count = total_items;
  rec.flops = static_cast<double>(total_items) * static_cast<double>(k);
  rec.bytes_moved = static_cast<double>(in_bytes + 2 * out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched exact tie-breaking top-k (matches method=0); 1 thread per task";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
