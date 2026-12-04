// ============================================================================
// File: cw26_rle_dec.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 26_rleDecode (INT32):
//         1D run-length decoder from [value, count, ...] with out_cap truncation.
//     Links directly against app/case_world/26_rleDecode/26_rleDecode.c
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
int32_t rleDecode(const int32_t* in, int32_t pairs, int32_t* out,
                  int32_t out_cap);
}

__global__ void cw26_rle_dec_kernel(const int32_t* __restrict__ in_all,
                                    int32_t batch, int32_t pairs,
                                    int32_t* __restrict__ out_all,
                                    int32_t out_cap,
                                    int32_t* __restrict__ out_lens,
                                    uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  const size_t in_stride = static_cast<size_t>(pairs) * 2;

  for (int32_t b = tid; b < batch; b += stride) {
    const int32_t* in = in_all + static_cast<size_t>(b) * in_stride;
    int32_t* out = out_all + static_cast<size_t>(b) * out_cap;
    int32_t o = 0;
    for (int32_t p = 0; p < pairs; ++p) {
      int32_t v = in[2 * p];
      int32_t c = in[2 * p + 1];
      for (int32_t i = 0; i < c && o < out_cap; ++i) {
        out[o++] = v;
      }
    }
    out_lens[b] = o;
  }
}

static constexpr int CW26_SMEM_THREADS = 256;
static constexpr int CW26_SMEM_BATCH = 256;
static constexpr int CW26_SMEM_PAIRS = 8;
static constexpr int CW26_SMEM_OUT_CAP = 24;
static constexpr int CW26_SMEM_REPS = 64;

__global__ void cw26_rle_dec_smem_kernel(const int32_t* __restrict__ in_all,
                                         int32_t* __restrict__ out_all,
                                         int32_t* __restrict__ out_lens,
                                         uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 16*256*4 (16KB) + 24*256*4 (24KB) + 256*4 (1KB) = 41KB <= 48KB
  __shared__ int32_t s_in[CW26_SMEM_PAIRS * 2][CW26_SMEM_BATCH];
  __shared__ int32_t s_out[CW26_SMEM_OUT_CAP][CW26_SMEM_BATCH];
  __shared__ int32_t s_lens[CW26_SMEM_BATCH];

  const int tid = threadIdx.x;
  const int32_t* g_in = in_all + static_cast<size_t>(tid) * (CW26_SMEM_PAIRS * 2);
  for (int i = 0; i < CW26_SMEM_PAIRS * 2; ++i) {
    s_in[i][tid] = g_in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW26_SMEM_REPS; ++rep) {
    int32_t delta = (rep < CW26_SMEM_REPS - 1) ? (rep + 1) : 0;
    int32_t o = 0;
#pragma unroll
    for (int32_t p = 0; p < CW26_SMEM_PAIRS; ++p) {
      int32_t v = s_in[2 * p][tid] + delta;
      int32_t c = s_in[2 * p + 1][tid];
      int32_t lim = o + c;
      if (lim > CW26_SMEM_OUT_CAP) lim = CW26_SMEM_OUT_CAP;
      for (; o < lim; ++o) {
        s_out[o][tid] = v;
      }
    }
    s_lens[tid] = o;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  int32_t* g_out = out_all + static_cast<size_t>(tid) * CW26_SMEM_OUT_CAP;
  for (int i = 0; i < CW26_SMEM_OUT_CAP; ++i) {
    g_out[i] = s_out[i][tid];
  }
  out_lens[tid] = s_lens[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int pairs_override = -1;
  int cap_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--pairs" && i + 1 < argc) {
      pairs_override = std::atoi(argv[++i]);
    } else if (arg == "--out-cap" && i + 1 < argc) {
      cap_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw26_rle_dec (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int32_t batch = CW26_SMEM_BATCH;
    constexpr int32_t pairs = CW26_SMEM_PAIRS;
    constexpr int32_t out_cap = CW26_SMEM_OUT_CAP;
    constexpr size_t in_stride = static_cast<size_t>(pairs) * 2;
    constexpr size_t in_words = static_cast<size_t>(batch) * in_stride;
    constexpr size_t out_words = static_cast<size_t>(batch) * static_cast<size_t>(out_cap);

    std::vector<int32_t> h_in(in_words);
    std::vector<int32_t> h_out(out_words, 0);
    std::vector<int32_t> h_lens(batch, 0);

    for (int32_t b = 0; b < batch; ++b) {
      int32_t* dst = h_in.data() + static_cast<size_t>(b) * in_stride;
      uint32_t seed = static_cast<uint32_t>(b * 2246822519u + 31u);
      for (int32_t p = 0; p < pairs; ++p) {
        seed = seed * 1664525u + 1013904223u;
        int32_t v = static_cast<int32_t>((seed >> 16) % 33u) - 16;
        int32_t c = (p % 13 == 1) ? 0 : static_cast<int32_t>(((seed >> 8) % 8u) + 1u);
        dst[2 * p] = v;
        dst[2 * p + 1] = c;
      }
    }

    int32_t *d_in = nullptr, *d_out = nullptr, *d_lens = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = in_words * sizeof(int32_t);
    const size_t out_bytes = out_words * sizeof(int32_t);
    const size_t lens_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_lens, lens_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw26_rle_dec_smem_kernel<<<1, CW26_SMEM_THREADS>>>(d_in, d_out, d_lens, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) launch_smem();
    CUDA_CHECK(cudaDeviceSynchronize());

    const int runs = (cli.iters > 0) ? cli.iters : 1;
    std::vector<double> us_samples;
    std::vector<double> cyc_samples;
    us_samples.reserve(runs);
    cyc_samples.reserve(runs);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    for (int it = 0; it < runs; ++it) {
      CUDA_CHECK(cudaEventRecord(ev_start));
      launch_smem();
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
      us_samples.push_back(static_cast<double>(ms) * 1000.0);

      uint64_t h_cyc = 0;
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_samples.push_back(static_cast<double>(h_cyc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    auto calc_median = [](const std::vector<double>& v) -> double {
      size_t mid = v.size() / 2;
      return (v.size() % 2 == 1) ? v[mid] : (0.5 * (v[mid - 1] + v[mid]));
    };

    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = calc_median(us_samples);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_lens.data(), d_lens, lens_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    });

    uint64_t total_out_items = 0;
    for (int32_t b = 0; b < batch; ++b) {
      total_out_items += static_cast<uint64_t>(h_lens[b]);
    }

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      std::vector<int32_t> ref_out(out_cap, 0);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      vs.mismatch_count = 0;
      for (int32_t b = 0; b < batch; ++b) {
        int32_t ref_len =
            rleDecode(h_in.data() + static_cast<size_t>(b) * in_stride, pairs,
                      ref_out.data(), out_cap);
        if (h_lens[b] != ref_len) {
          ++vs.mismatch_count;
          continue;
        }
        const int32_t* got = h_out.data() + static_cast<size_t>(b) * out_cap;
        for (int32_t j = 0; j < ref_len; ++j) {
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
    CUDA_CHECK(cudaFree(d_lens));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw26_rle_dec";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",P=" + std::to_string(pairs) +
                     ",Cap=" + std::to_string(out_cap) + ",reps=" +
                     std::to_string(CW26_SMEM_REPS);
    rec.denom_type = "out_item";
    rec.denom_count = static_cast<uint64_t>(CW26_SMEM_REPS) * total_out_items;
    rec.flops = static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(CW26_SMEM_REPS) *
                      (static_cast<double>(in_bytes) +
                       static_cast<double>(total_out_items * sizeof(int32_t)) +
                       static_cast<double>(lens_bytes));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW26_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 41KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t batch = 1;
  int32_t pairs = 16;
  int32_t out_cap = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    pairs = 16;
    out_cap = 64;
  } else if (cli.tier == "sm1") {
    batch = 1024;
    pairs = 64;
    out_cap = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 32768;
    pairs = 64;
    out_cap = 256;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    pairs = (pairs_override > 0) ? pairs_override : 64;
    out_cap = (cap_override > 0) ? cap_override : 256;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (pairs_override > 0) pairs = pairs_override;
  if (cap_override > 0) out_cap = cap_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t in_stride = static_cast<size_t>(pairs) * 2;
  const size_t in_words = static_cast<size_t>(batch) * in_stride;
  const size_t out_words = static_cast<size_t>(batch) * static_cast<size_t>(out_cap);

  std::vector<int32_t> h_in(in_words);
  std::vector<int32_t> h_out(out_words, 0);
  std::vector<int32_t> h_lens(batch, 0);

  for (int32_t b = 0; b < batch; ++b) {
    int32_t* dst = h_in.data() + static_cast<size_t>(b) * in_stride;
    uint32_t seed = static_cast<uint32_t>(b * 2246822519u + 31u);
    for (int32_t p = 0; p < pairs; ++p) {
      seed = seed * 1664525u + 1013904223u;
      int32_t v = static_cast<int32_t>((seed >> 16) % 33u) - 16;
      // Include occasional zero-count pairs and average run ~4.5 to fill out_cap.
      int32_t c = (p % 13 == 1) ? 0 : static_cast<int32_t>(((seed >> 8) % 8u) + 1u);
      dst[2 * p] = v;
      dst[2 * p + 1] = c;
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr, *d_lens = nullptr;
  const size_t in_bytes = in_words * sizeof(int32_t);
  const size_t out_bytes = out_words * sizeof(int32_t);
  const size_t lens_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_lens, lens_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw26_rle_dec_kernel<<<blocks, threads>>>(d_in, batch, pairs, d_out, out_cap,
                                             d_lens, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_lens.data(), d_lens, lens_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  });

  uint64_t total_out_items = 0;
  for (int32_t b = 0; b < batch; ++b) {
    total_out_items += static_cast<uint64_t>(h_lens[b]);
  }

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    const int32_t check_batch = (batch < 64) ? batch : 64;
    std::vector<int32_t> ref_out(out_cap, 0);
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    vs.mismatch_count = 0;
    for (int32_t b = 0; b < check_batch; ++b) {
      int32_t ref_len =
          rleDecode(h_in.data() + static_cast<size_t>(b) * in_stride, pairs,
                    ref_out.data(), out_cap);
      if (h_lens[b] != ref_len) {
        ++vs.mismatch_count;
        continue;
      }
      const int32_t* got = h_out.data() + static_cast<size_t>(b) * out_cap;
      for (int32_t j = 0; j < ref_len; ++j) {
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
  CUDA_CHECK(cudaFree(d_lens));

  BenchRecord rec;
  rec.case_id = "cw26_rle_dec";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",P=" + std::to_string(pairs) +
                   ",Cap=" + std::to_string(out_cap);
  rec.denom_type = "out_item";
  rec.denom_count = total_out_items;
  rec.flops = static_cast<double>(total_out_items);
  rec.bytes_moved = static_cast<double>(in_bytes) +
                    static_cast<double>(total_out_items * sizeof(int32_t)) +
                    static_cast<double>(lens_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-stream batched 1D RLE decode with capacity truncation";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
