// ============================================================================
// File: backends/gpu_nv/case_world/cw02_times_table.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw02 times_table (triangular int32
//     multiplication table, i = 1..n, j = 1..i).
//     Links directly against app/case_world/02_times_table/cw02_l1_times_table.c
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
void times_table(int32_t n, int32_t* table);
}

static constexpr int SMEM_MAX_BATCH = 256;
static constexpr int SMEM_MAX_OUT_ELEMS = 256 * 45;
static constexpr int SMEM_THREADS = 256;
static constexpr int SMEM_REPS = 64;

__global__ void cw02_times_table_kernel(const int32_t* __restrict__ n_arr,
                                        int32_t* __restrict__ tables,
                                        int32_t stride_elems, int batch,
                                        uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = idx; b < batch; b += stride) {
    int32_t n = n_arr[b];
    if (n <= 0) continue;
    int32_t* dst =
        tables + static_cast<size_t>(b) * static_cast<size_t>(stride_elems);
    int32_t pos = 0;
    for (int32_t i = 1; i <= n; ++i) {
      for (int32_t j = 1; j <= i; ++j) {
        dst[pos++] =
            static_cast<int32_t>(static_cast<uint32_t>(i) *
                                 static_cast<uint32_t>(j));
      }
    }
  }
}

__global__ void cw02_times_table_smem_kernel(const int32_t* __restrict__ n_arr,
                                             int32_t* __restrict__ tables,
                                             int32_t stride_elems, int batch,
                                             int reps,
                                             uint64_t* __restrict__ d_cyc) {
  // 256*4 (1 KB) + 256*45*4 (45 KB) = 46 KB (< 48 KB SMEM / 64 KB LDS)
  // Transposed layout s_tables[pos * SMEM_MAX_BATCH + b] avoids bank conflicts.
  __shared__ int32_t s_n[SMEM_MAX_BATCH];
  __shared__ int32_t s_tables[SMEM_MAX_OUT_ELEMS];

  const int tid = threadIdx.x;
  for (int b = tid; b < batch; b += blockDim.x) {
    s_n[b] = n_arr[b];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    uint32_t delta = static_cast<uint32_t>(reps - 1 - r);
    for (int b = tid; b < batch; b += blockDim.x) {
      int32_t n = s_n[b];
      if (n == 9) {
        int32_t pos = 0;
#pragma unroll
        for (int32_t i = 1; i <= 9; ++i) {
#pragma unroll
          for (int32_t j = 1; j <= i; ++j) {
            s_tables[pos * SMEM_MAX_BATCH + b] = static_cast<int32_t>(
                static_cast<uint32_t>(i * j) + delta);
            ++pos;
          }
        }
      } else if (n > 0) {
        int32_t pos = 0;
        for (int32_t i = 1; i <= n; ++i) {
          for (int32_t j = 1; j <= i; ++j) {
            s_tables[pos * SMEM_MAX_BATCH + b] = static_cast<int32_t>(
                static_cast<uint32_t>(i) * static_cast<uint32_t>(j) + delta);
            ++pos;
          }
        }
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int b = tid; b < batch; b += blockDim.x) {
    int32_t* g_dst =
        tables + static_cast<size_t>(b) * static_cast<size_t>(stride_elems);
    for (int32_t pos = 0; pos < stride_elems; ++pos) {
      g_dst[pos] = s_tables[pos * SMEM_MAX_BATCH + b];
    }
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int batch_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(
        stderr,
        "Unsupported --impl %s for cw02_times_table (only cuda_core)\n",
        cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t n = 9;
    const int batch = SMEM_MAX_BATCH;
    const int32_t table_len = n * (n + 1) / 2;  // 45
    const uint64_t base_items = static_cast<uint64_t>(batch) * table_len;
    std::vector<int32_t> h_n(batch, n);
    std::vector<int32_t> h_tables(static_cast<size_t>(base_items), 0);
    size_t in_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    size_t out_bytes = static_cast<size_t>(base_items) * sizeof(int32_t);

    int32_t *d_n = nullptr, *d_tables = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_n, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_tables, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_n, h_n.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw02_times_table_smem_kernel<<<1, SMEM_THREADS>>>(
          d_n, d_tables, table_len, batch, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_tables.data(), d_tables, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(base_items);
    if (cli.verify) {
      std::vector<int32_t> h_ref(table_len, 0);
      times_table(n, h_ref.data());
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(base_items);
      for (int b = 0; b < batch; ++b) {
        const int32_t* got = h_tables.data() + static_cast<size_t>(b) * table_len;
        for (int32_t j = 0; j < table_len; ++j) {
          if (got[j] != h_ref[j]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_n));
    CUDA_CHECK(cudaFree(d_tables));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_items = base_items * static_cast<uint64_t>(SMEM_REPS);
    BenchRecord rec;
    rec.case_id = "cw02_times_table";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",T=" + std::to_string(table_len) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "item";
    rec.denom_count = total_items;
    rec.flops = static_cast<double>(total_items);
    rec.bytes_moved = static_cast<double>(in_bytes + out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident triangular times_table (transposed zero-bank-conflict, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 9;
  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 9;
    batch = 1;
  } else if (cli.tier == "sm1") {
    n = 9;
    batch = 4096;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 9;
    batch = 65536;
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : 9;
    batch = (batch_override > 0) ? batch_override : 4096;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (batch_override > 0) batch = batch_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  int32_t table_len = n * (n + 1) / 2;
  uint64_t total_items =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(table_len);

  std::vector<int32_t> h_n(batch, n);
  std::vector<int32_t> h_tables(static_cast<size_t>(total_items), 0);

  size_t in_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  size_t out_bytes = static_cast<size_t>(total_items) * sizeof(int32_t);

  int32_t *d_n = nullptr, *d_tables = nullptr;
  CUDA_CHECK(cudaMalloc(&d_n, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_tables, out_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_n, h_n.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw02_times_table_kernel<<<blocks, threads>>>(d_n, d_tables, table_len,
                                                 batch, sm_hits);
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
        cudaMemcpy(h_tables.data(), d_tables, out_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(total_items);
  if (cli.verify) {
    std::vector<int32_t> h_ref(table_len, 0);
    times_table(n, h_ref.data());
    int check_batch = (batch < 64) ? batch : 64;
    vs.mode = (check_batch == batch) ? "full" : "sampled_first_64";
    vs.checked_elements =
        static_cast<size_t>(check_batch) * static_cast<size_t>(table_len);
    for (int b = 0; b < check_batch; ++b) {
      const int32_t* got =
          h_tables.data() + static_cast<size_t>(b) * table_len;
      for (int32_t j = 0; j < table_len; ++j) {
        if (got[j] != h_ref[j]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[j]) -
                                  static_cast<double>(h_ref[j]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_n));
  CUDA_CHECK(cudaFree(d_tables));

  BenchRecord rec;
  rec.case_id = "cw02_times_table";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc =
      "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
      ",T=" + std::to_string(table_len);
  rec.denom_type = "item";
  rec.denom_count = total_items;
  rec.flops = static_cast<double>(total_items);
  rec.bytes_moved = static_cast<double>(in_bytes + out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched triangular multiplication table; 1 thread per task";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
