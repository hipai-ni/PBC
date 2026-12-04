// ============================================================================
// File: backends/gpu_nv/case_world/cw01_narcissus.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw01 NarcissusNumber (3-digit Armstrong
//     numbers in [100, 999], int32).
//     Links directly against app/case_world/01_NarcissusNumber/cw01_NarcissusNumber.c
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
int32_t NarcissusNumber(int32_t* out, int32_t out_cap);
}

static constexpr int32_t kCandidatesPerTask = 900;
static constexpr int32_t kOutCap = 8;

static constexpr int SMEM_MAX_BATCH = 256;
static constexpr int SMEM_THREADS = 256;
static constexpr int SMEM_REPS = 16;

__global__ void cw01_narcissus_kernel(const int32_t* __restrict__ i_lo,
                                      const int32_t* __restrict__ i_hi,
                                      int32_t* __restrict__ out,
                                      int32_t* __restrict__ counts,
                                      int32_t out_cap, int batch,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = idx; b < batch; b += stride) {
    int32_t lo = i_lo[b];
    int32_t hi = i_hi[b];
    int32_t count = 0;
    int32_t* dst = out + static_cast<size_t>(b) * static_cast<size_t>(out_cap);
    for (int32_t i = lo; i <= hi; ++i) {
      int32_t i3 = i * i * i;
      int32_t i100 = i * 100;
      for (int32_t j = 0; j <= 9; ++j) {
        int32_t j3 = j * j * j;
        int32_t ij = i100 + j * 10;
        for (int32_t k = 0; k <= 9; ++k) {
          int32_t n = ij + k;
          int32_t s = i3 + j3 + k * k * k;
          if (s == n) {
            if (count < out_cap) {
              dst[count] = n;
            }
            ++count;
          }
        }
      }
    }
    counts[b] = count;
  }
}

__global__ void cw01_narcissus_smem_kernel(const int32_t* __restrict__ i_lo,
                                           const int32_t* __restrict__ i_hi,
                                           int32_t* __restrict__ out,
                                           int32_t* __restrict__ counts,
                                           int32_t out_cap, int batch,
                                           int reps,
                                           uint64_t* __restrict__ d_cyc) {
  // 256*4 + 256*4 + 8*256*4 + 256*4 = 11 KB (< 48 KB SMEM / 64 KB LDS)
  // Transposed s_out[kOutCap][SMEM_MAX_BATCH] avoids SMEM/LDS bank conflicts.
  __shared__ int32_t s_i_lo[SMEM_MAX_BATCH];
  __shared__ int32_t s_i_hi[SMEM_MAX_BATCH];
  __shared__ int32_t s_out[kOutCap][SMEM_MAX_BATCH];
  __shared__ int32_t s_counts[SMEM_MAX_BATCH];

  const int tid = threadIdx.x;
  for (int b = tid; b < batch; b += blockDim.x) {
    s_i_lo[b] = i_lo[b];
    s_i_hi[b] = i_hi[b];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    for (int b = tid; b < batch; b += blockDim.x) {
      int32_t lo = s_i_lo[b];
      int32_t hi = s_i_hi[b];
      int32_t count = 0;
      for (int32_t i = lo; i <= hi; ++i) {
        int32_t i3 = i * i * i;
        int32_t i100 = i * 100;
        for (int32_t j = 0; j <= 9; ++j) {
          int32_t j3 = j * j * j;
          int32_t ij = i100 + j * 10;
          int32_t ij_diff = i3 + j3 - ij - delta;
#pragma unroll
          for (int32_t k = 0; k <= 9; ++k) {
            if (ij_diff + k * k * k == k) {
              if (count < out_cap) {
                s_out[count][b] = ij + k;
              }
              ++count;
            }
          }
        }
      }
      s_counts[b] = count;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int b = tid; b < batch; b += blockDim.x) {
    counts[b] = s_counts[b];
    int32_t* g_dst = out + static_cast<size_t>(b) * static_cast<size_t>(out_cap);
    for (int32_t j = 0; j < out_cap; ++j) {
      g_dst[j] = s_out[j][b];
    }
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw01_narcissus (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = SMEM_MAX_BATCH;
    std::vector<int32_t> h_i_lo(batch, 1), h_i_hi(batch, 9);
    std::vector<int32_t> h_out(static_cast<size_t>(batch) * kOutCap, 0);
    std::vector<int32_t> h_counts(batch, 0);
    size_t in_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    size_t out_bytes = static_cast<size_t>(batch) * kOutCap * sizeof(int32_t);

    int32_t *d_i_lo = nullptr, *d_i_hi = nullptr, *d_out = nullptr, *d_counts = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_i_lo, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_i_hi, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_i_lo, h_i_lo.data(), in_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_i_hi, h_i_hi.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw01_narcissus_smem_kernel<<<1, SMEM_THREADS>>>(
          d_i_lo, d_i_hi, d_out, d_counts, kOutCap, batch, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, in_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch) * (kOutCap + 1);
    if (cli.verify) {
      int32_t ref_out[kOutCap] = {0};
      int32_t ref_cnt = NarcissusNumber(ref_out, kOutCap);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch) * (ref_cnt + 1);
      for (int b = 0; b < batch; ++b) {
        if (h_counts[b] != ref_cnt) ++vs.mismatch_count;
        int32_t cmp_n = (ref_cnt < kOutCap) ? ref_cnt : kOutCap;
        for (int j = 0; j < cmp_n; ++j) {
          if (h_out[static_cast<size_t>(b) * kOutCap + j] != ref_out[j]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_i_lo));
    CUDA_CHECK(cudaFree(d_i_hi));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t denom_count = static_cast<uint64_t>(batch) * kCandidatesPerTask * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw01_narcissus";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",range=[100,999],reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "candidate";
    rec.denom_count = denom_count;
    rec.flops = static_cast<double>(denom_count) * 9.0;
    rec.bytes_moved = static_cast<double>(2 * in_bytes + out_bytes + in_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 3-digit Armstrong search (transposed zero-bank-conflict, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
  } else if (cli.tier == "sm1") {
    batch = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_i_lo(batch, 1);
  std::vector<int32_t> h_i_hi(batch, 9);
  std::vector<int32_t> h_out(static_cast<size_t>(batch) * kOutCap, 0);
  std::vector<int32_t> h_counts(batch, 0);

  size_t in_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  size_t out_bytes = static_cast<size_t>(batch) * kOutCap * sizeof(int32_t);

  int32_t *d_i_lo = nullptr, *d_i_hi = nullptr, *d_out = nullptr,
          *d_counts = nullptr;
  CUDA_CHECK(cudaMalloc(&d_i_lo, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_i_hi, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_counts, in_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(
        cudaMemcpy(d_i_lo, h_i_lo.data(), in_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_i_hi, h_i_hi.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw01_narcissus_kernel<<<blocks, threads>>>(d_i_lo, d_i_hi, d_out, d_counts,
                                               kOutCap, batch, sm_hits);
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
        cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_counts.data(), d_counts, in_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch) * (kOutCap + 1);
  if (cli.verify) {
    int32_t ref_out[kOutCap] = {0};
    int32_t ref_cnt = NarcissusNumber(ref_out, kOutCap);
    int check_batch = (batch < 64) ? batch : 64;
    vs.mode = (check_batch == batch) ? "full" : "sampled_first_64";
    vs.checked_elements = static_cast<size_t>(check_batch) * (ref_cnt + 1);
    for (int b = 0; b < check_batch; ++b) {
      if (h_counts[b] != ref_cnt) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_counts[b]) -
                                static_cast<double>(ref_cnt));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
      int32_t cmp_n = (ref_cnt < kOutCap) ? ref_cnt : kOutCap;
      for (int j = 0; j < cmp_n; ++j) {
        int32_t got = h_out[static_cast<size_t>(b) * kOutCap + j];
        if (got != ref_out[j]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got) -
                                  static_cast<double>(ref_out[j]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_i_lo));
  CUDA_CHECK(cudaFree(d_i_hi));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_counts));

  uint64_t denom_count =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(kCandidatesPerTask);

  BenchRecord rec;
  rec.case_id = "cw01_narcissus";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",range=[100,999]";
  rec.denom_type = "candidate";
  rec.denom_count = denom_count;
  rec.flops = static_cast<double>(denom_count) * 9.0;
  rec.bytes_moved = static_cast<double>(2 * in_bytes + out_bytes + in_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched 3-digit Armstrong search; 1 thread per task";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
