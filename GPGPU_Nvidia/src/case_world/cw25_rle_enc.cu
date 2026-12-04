// ============================================================================
// File: cw25_rle_enc.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 25_rleEncode (INT32):
//         1D run-length encoder [value, count, ...] with run length capped at 255.
//     Links directly against app/case_world/25_rleEncode/cw25_rleEncode.c
//     (-DL1_REFERENCE_ONLY) for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int32_t rleEncode(const int32_t* in, int32_t n, int32_t* out);
}

__global__ void cw25_rle_enc_kernel(const int32_t* __restrict__ in_all,
                                    int32_t batch, int32_t n,
                                    int32_t* __restrict__ out_all,
                                    int32_t* __restrict__ out_pairs,
                                    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  const size_t out_stride = static_cast<size_t>(n) * 2;

  for (int32_t b = tid; b < batch; b += stride) {
    const int32_t* in = in_all + static_cast<size_t>(b) * n;
    int32_t* out = out_all + static_cast<size_t>(b) * out_stride;
    int32_t i = 0;
    int32_t p = 0;
    while (i < n) {
      int32_t v = in[i];
      int32_t c = 1;
      while (i + c < n && in[i + c] == v && c < 255) {
        ++c;
      }
      out[p++] = v;
      out[p++] = c;
      i += c;
    }
    out_pairs[b] = p / 2;
  }
}

static constexpr int SMEM_BATCH = 128;
static constexpr int SMEM_N = 24;
static constexpr int SMEM_OUT_STRIDE = SMEM_N * 2;
static constexpr int SMEM_THREADS = 128;
static constexpr int SMEM_REPS = 64;

__global__ void cw25_rle_enc_smem_kernel(const int32_t* __restrict__ in_all,
                                         int32_t* __restrict__ out_all,
                                         int32_t* __restrict__ out_pairs,
                                         int reps,
                                         uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_in[SMEM_N][SMEM_BATCH];
  __shared__ int32_t s_out[SMEM_OUT_STRIDE][SMEM_BATCH];
  __shared__ int32_t s_pairs[SMEM_BATCH];

  const int tid = threadIdx.x;
  for (int i = 0; i < SMEM_N; ++i) s_in[i][tid] = in_all[tid * SMEM_N + i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    int32_t delta = reps - 1 - rep;
    int32_t i = 0, p = 0;
    while (i < SMEM_N) {
      int32_t raw_v = s_in[i][tid];
      int32_t c = 1;
      while (i + c < SMEM_N && s_in[i + c][tid] == raw_v && c < 255) {
        ++c;
      }
      s_out[p][tid] = raw_v + delta;
      s_out[p + 1][tid] = c;
      p += 2;
      i += c;
    }
    s_pairs[tid] = p >> 1;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  int32_t pairs = s_pairs[tid];
  out_pairs[tid] = pairs;
  for (int j = 0; j < pairs * 2; ++j) {
    out_all[tid * SMEM_OUT_STRIDE + j] = s_out[j][tid];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw25_rle_enc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t batch = SMEM_BATCH, n = SMEM_N;
    const size_t base_items = static_cast<size_t>(batch) * n;
    const size_t out_stride = SMEM_OUT_STRIDE;
    const size_t out_words = static_cast<size_t>(batch) * out_stride;
    std::vector<int32_t> h_in(base_items), h_out(out_words, 0), h_pairs(batch, 0);
    for (int32_t b = 0; b < batch; ++b) {
      int32_t* dst = h_in.data() + static_cast<size_t>(b) * n;
      int32_t i = 0;
      uint32_t seed = static_cast<uint32_t>(b * 2654435761u + 17u);
      while (i < n) {
        seed = seed * 1664525u + 1013904223u;
        int32_t val = static_cast<int32_t>((seed >> 16) % 17u) - 8;
        int32_t run = static_cast<int32_t>(((seed >> 8) % 9u) + 1u);
        for (int32_t k = 0; k < run && i < n; ++k) dst[i++] = val;
      }
    }

    int32_t *d_in = nullptr, *d_out = nullptr, *d_pairs = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = base_items * sizeof(int32_t);
    const size_t out_bytes = out_words * sizeof(int32_t);
    const size_t pairs_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_pairs, pairs_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw25_rle_enc_smem_kernel<<<1, SMEM_THREADS>>>(d_in, d_out, d_pairs, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_pairs.data(), d_pairs, pairs_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    uint64_t total_out_words = 0;
    for (int32_t b = 0; b < batch; ++b) total_out_words += static_cast<uint64_t>(h_pairs[b]) * 2ULL;

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      std::vector<int32_t> ref_out(out_stride, 0);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      for (int32_t b = 0; b < batch; ++b) {
        int32_t ref_pairs = rleEncode(h_in.data() + static_cast<size_t>(b) * n, n, ref_out.data());
        if (h_pairs[b] != ref_pairs) { ++vs.mismatch_count; continue; }
        const int32_t* got = h_out.data() + static_cast<size_t>(b) * out_stride;
        for (int32_t j = 0; j < ref_pairs * 2; ++j) {
          if (got[j] != ref_out[j]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_pairs));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_items = static_cast<uint64_t>(base_items) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw25_rle_enc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "item";
    rec.denom_count = total_items;
    rec.flops = static_cast<double>(total_items);
    rec.bytes_moved = (static_cast<double>(in_bytes) +
                       static_cast<double>(total_out_words * sizeof(int32_t)) +
                       static_cast<double>(pairs_bytes)) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 1D RLE encode (transposed 36.5 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t batch = 1;
  int32_t n = 260;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 260;
  } else if (cli.tier == "sm1") {
    batch = 1024;
    n = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 32768;
    n = 256;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    n = (n_override > 0) ? n_override : 256;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_items = static_cast<size_t>(batch) * static_cast<size_t>(n);
  const size_t out_stride = static_cast<size_t>(n) * 2;
  const size_t out_words = static_cast<size_t>(batch) * out_stride;

  std::vector<int32_t> h_in(total_items);
  std::vector<int32_t> h_out(out_words, 0);
  std::vector<int32_t> h_pairs(batch, 0);

  for (int32_t b = 0; b < batch; ++b) {
    int32_t* dst = h_in.data() + static_cast<size_t>(b) * n;
    if (b == 0 && n >= 260) {
      // Exercise >255 run split on task 0.
      for (int32_t i = 0; i < n; ++i) dst[i] = 42;
    } else {
      int32_t i = 0;
      uint32_t seed = static_cast<uint32_t>(b * 2654435761u + 17u);
      while (i < n) {
        seed = seed * 1664525u + 1013904223u;
        int32_t val = static_cast<int32_t>((seed >> 16) % 17u) - 8;
        int32_t run = static_cast<int32_t>(((seed >> 8) % 9u) + 1u);
        for (int32_t k = 0; k < run && i < n; ++k) {
          dst[i++] = val;
        }
      }
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr, *d_pairs = nullptr;
  const size_t in_bytes = total_items * sizeof(int32_t);
  const size_t out_bytes = out_words * sizeof(int32_t);
  const size_t pairs_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_pairs, pairs_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw25_rle_enc_kernel<<<blocks, threads>>>(d_in, batch, n, d_out, d_pairs,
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
    CUDA_CHECK(cudaMemcpy(h_pairs.data(), d_pairs, pairs_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  });

  uint64_t total_out_words = 0;
  for (int32_t b = 0; b < batch; ++b) {
    total_out_words += static_cast<uint64_t>(h_pairs[b]) * 2ULL;
  }

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    const int32_t check_batch = (batch < 64) ? batch : 64;
    std::vector<int32_t> ref_out(out_stride, 0);
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    vs.mismatch_count = 0;
    for (int32_t b = 0; b < check_batch; ++b) {
      int32_t ref_pairs =
          rleEncode(h_in.data() + static_cast<size_t>(b) * n, n, ref_out.data());
      if (h_pairs[b] != ref_pairs) {
        ++vs.mismatch_count;
        continue;
      }
      const int32_t* got = h_out.data() + static_cast<size_t>(b) * out_stride;
      for (int32_t j = 0; j < ref_pairs * 2; ++j) {
        if (got[j] != ref_out[j]) {
          ++vs.mismatch_count;
          double d = std::fabs(static_cast<double>(got[j]) -
                               static_cast<double>(ref_out[j]));
          if (d > vs.max_abs_err) vs.max_abs_err = d;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_pairs));

  BenchRecord rec;
  rec.case_id = "cw25_rle_enc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "item";
  rec.denom_count = static_cast<uint64_t>(total_items);
  rec.flops = static_cast<double>(total_items);
  rec.bytes_moved = static_cast<double>(in_bytes) +
                    static_cast<double>(total_out_words * sizeof(int32_t)) +
                    static_cast<double>(pairs_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-stream batched 1D RLE encode (max run 255)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
