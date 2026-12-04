// ============================================================================
// File: cw27_rle2d_enc.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 27_rle2DEncode (INT32):
//         Per-row 2D RLE encoder (0 <= w <= 32), row layout [npairs, v0, c0, ...].
//     Links directly against app/case_world/27_rle2DEncode/27_rle2DEncode.c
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
int32_t rle2DEncode(const int32_t* in, int32_t h, int32_t w, int32_t* out,
                    int32_t out_cap);
}

__global__ void cw27_rle2d_enc_kernel(const int32_t* __restrict__ in_all,
                                      int32_t batch, int32_t h, int32_t w,
                                      int32_t* __restrict__ out_all,
                                      int32_t out_cap,
                                      int32_t* __restrict__ out_lens,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  const size_t img_pixels = static_cast<size_t>(h) * static_cast<size_t>(w);

  for (int32_t b = tid; b < batch; b += stride) {
    const int32_t* in = in_all + static_cast<size_t>(b) * img_pixels;
    int32_t* out = out_all + static_cast<size_t>(b) * out_cap;
    if (h <= 0 || w < 0 || w > 32 || out_cap < 0) {
      out_lens[b] = (h <= 0) ? 0 : -1;
      continue;
    }
    int32_t pos = 0;
    bool overflow = false;
    for (int32_t r = 0; r < h; ++r) {
      int32_t tmp[64];
      int32_t i = 0;
      int32_t p = 0;
      while (i < w) {
        int32_t v = in[r * w + i];
        int32_t c = 1;
        while (i + c < w && in[r * w + i + c] == v && c < 255) {
          ++c;
        }
        if (p + 2 > 64) {
          overflow = true;
          break;
        }
        tmp[p++] = v;
        tmp[p++] = c;
        i += c;
      }
      if (overflow) break;
      int32_t pairs = p / 2;
      int32_t need = 1 + pairs * 2;
      if (pos + need > out_cap) {
        overflow = true;
        break;
      }
      out[pos++] = pairs;
      for (int32_t k = 0; k < pairs * 2; ++k) {
        out[pos++] = tmp[k];
      }
    }
    out_lens[b] = overflow ? -1 : pos;
  }
}

static constexpr int CW27_SMEM_THREADS = 256;
static constexpr int CW27_SMEM_BATCH = 256;
static constexpr int CW27_SMEM_H = 2;
static constexpr int CW27_SMEM_W = 6;
static constexpr int CW27_SMEM_IMG_PIX = CW27_SMEM_H * CW27_SMEM_W;
static constexpr int CW27_SMEM_OUT_CAP = CW27_SMEM_H * (1 + 2 * CW27_SMEM_W);
static constexpr int CW27_SMEM_REPS = 64;

__global__ void cw27_rle2d_enc_smem_kernel(const int32_t* __restrict__ in_all,
                                           int32_t* __restrict__ out_all,
                                           int32_t* __restrict__ out_lens,
                                           uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 12*256*4 (12KB) + 26*256*4 (26KB) + 256*4 (1KB) = 39KB <= 48KB
  __shared__ int32_t s_in[CW27_SMEM_IMG_PIX][CW27_SMEM_BATCH];
  __shared__ int32_t s_out[CW27_SMEM_OUT_CAP][CW27_SMEM_BATCH];
  __shared__ int32_t s_lens[CW27_SMEM_BATCH];

  const int tid = threadIdx.x;
  const int32_t* g_in = in_all + static_cast<size_t>(tid) * CW27_SMEM_IMG_PIX;
  for (int i = 0; i < CW27_SMEM_IMG_PIX; ++i) {
    s_in[i][tid] = g_in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW27_SMEM_REPS; ++rep) {
    int32_t delta = (rep < CW27_SMEM_REPS - 1) ? (rep + 1) : 0;
    int32_t pos = 0;
    for (int32_t r = 0; r < CW27_SMEM_H; ++r) {
      const int32_t row_base = r * CW27_SMEM_W;
      const int32_t pairs_pos = pos++;
      int32_t pairs = 0;
      int32_t i = 0;
      while (i < CW27_SMEM_W) {
        int32_t raw_v = s_in[row_base + i][tid];
        int32_t c = 1;
        while (i + c < CW27_SMEM_W && s_in[row_base + i + c][tid] == raw_v) {
          ++c;
        }
        s_out[pos][tid] = raw_v + delta;
        s_out[pos + 1][tid] = c;
        pos += 2;
        ++pairs;
        i += c;
      }
      s_out[pairs_pos][tid] = pairs;
    }
    s_lens[tid] = pos;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  int32_t* g_out = out_all + static_cast<size_t>(tid) * CW27_SMEM_OUT_CAP;
  for (int i = 0; i < CW27_SMEM_OUT_CAP; ++i) {
    g_out[i] = s_out[i][tid];
  }
  out_lens[tid] = s_lens[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int h_override = -1;
  int w_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--h" && i + 1 < argc) {
      h_override = std::atoi(argv[++i]);
    } else if (arg == "--w" && i + 1 < argc) {
      w_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw27_rle2d_enc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int32_t batch = CW27_SMEM_BATCH;
    constexpr int32_t h = CW27_SMEM_H;
    constexpr int32_t w = CW27_SMEM_W;
    constexpr int32_t out_cap = CW27_SMEM_OUT_CAP;
    constexpr size_t img_pixels = static_cast<size_t>(h) * static_cast<size_t>(w);
    constexpr size_t total_pixels = static_cast<size_t>(batch) * img_pixels;
    constexpr size_t total_out_cap = static_cast<size_t>(batch) * static_cast<size_t>(out_cap);

    std::vector<int32_t> h_in(total_pixels);
    std::vector<int32_t> h_out(total_out_cap, 0);
    std::vector<int32_t> h_lens(batch, 0);

    for (int32_t b = 0; b < batch; ++b) {
      uint32_t seed = static_cast<uint32_t>(b * 3266489917u + 13u);
      int32_t* img = h_in.data() + static_cast<size_t>(b) * img_pixels;
      for (int32_t r = 0; r < h; ++r) {
        int32_t c = 0;
        while (c < w) {
          seed = seed * 1664525u + 1013904223u;
          int32_t val = static_cast<int32_t>((seed >> 16) % 9u) - 4;
          int32_t run = static_cast<int32_t>(((seed >> 8) % 6u) + 1u);
          for (int32_t k = 0; k < run && c < w; ++k) {
            img[r * w + c] = val;
            ++c;
          }
        }
      }
    }

    int32_t *d_in = nullptr, *d_out = nullptr, *d_lens = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = total_pixels * sizeof(int32_t);
    const size_t out_bytes = total_out_cap * sizeof(int32_t);
    const size_t lens_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_lens, lens_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw27_rle2d_enc_smem_kernel<<<1, CW27_SMEM_THREADS>>>(d_in, d_out, d_lens, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < cli.warmup; ++i) launch_smem();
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

    uint64_t total_out_words = 0;
    for (int32_t b = 0; b < batch; ++b) {
      if (h_lens[b] > 0) total_out_words += static_cast<uint64_t>(h_lens[b]);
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
            rle2DEncode(h_in.data() + static_cast<size_t>(b) * img_pixels, h, w,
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
    rec.case_id = "cw27_rle2d_enc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",H=" + std::to_string(h) +
                     ",W=" + std::to_string(w) + ",reps=" +
                     std::to_string(CW27_SMEM_REPS);
    rec.denom_type = "pixel";
    rec.denom_count = static_cast<uint64_t>(CW27_SMEM_REPS) *
                      static_cast<uint64_t>(total_pixels);
    rec.flops = static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(CW27_SMEM_REPS) *
                      (static_cast<double>(in_bytes) +
                       static_cast<double>(total_out_words * sizeof(int32_t)) +
                       static_cast<double>(lens_bytes));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW27_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 39KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t batch = 1;
  int32_t h = 8;
  int32_t w = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    h = 8;
    w = 16;
  } else if (cli.tier == "sm1") {
    batch = 512;
    h = 16;
    w = 32;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 16384;
    h = 16;
    w = 32;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 2048;
    h = (h_override > 0) ? h_override : 16;
    w = (w_override > 0) ? w_override : 32;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (h_override > 0) h = h_override;
  if (w_override > 0) w = w_override;
  if (w < 0 || w > 32) {
    std::fprintf(stderr, "w=%d must satisfy 0 <= w <= 32\n", w);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int32_t out_cap = h * (1 + 2 * w);
  const size_t img_pixels = static_cast<size_t>(h) * static_cast<size_t>(w);
  const size_t total_pixels = static_cast<size_t>(batch) * img_pixels;
  const size_t total_out_cap = static_cast<size_t>(batch) * static_cast<size_t>(out_cap);

  std::vector<int32_t> h_in(total_pixels);
  std::vector<int32_t> h_out(total_out_cap, 0);
  std::vector<int32_t> h_lens(batch, 0);

  for (int32_t b = 0; b < batch; ++b) {
    uint32_t seed = static_cast<uint32_t>(b * 3266489917u + 13u);
    int32_t* img = h_in.data() + static_cast<size_t>(b) * img_pixels;
    for (int32_t r = 0; r < h; ++r) {
      int32_t c = 0;
      while (c < w) {
        seed = seed * 1664525u + 1013904223u;
        int32_t val = static_cast<int32_t>((seed >> 16) % 9u) - 4;
        int32_t run = static_cast<int32_t>(((seed >> 8) % 6u) + 1u);
        for (int32_t k = 0; k < run && c < w; ++k) {
          img[r * w + c] = val;
          ++c;
        }
      }
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr, *d_lens = nullptr;
  const size_t in_bytes = total_pixels * sizeof(int32_t);
  const size_t out_bytes = total_out_cap * sizeof(int32_t);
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
    cw27_rle2d_enc_kernel<<<blocks, threads>>>(d_in, batch, h, w, d_out,
                                               out_cap, d_lens, sm_hits);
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

  uint64_t total_out_words = 0;
  for (int32_t b = 0; b < batch; ++b) {
    if (h_lens[b] > 0) total_out_words += static_cast<uint64_t>(h_lens[b]);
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
          rle2DEncode(h_in.data() + static_cast<size_t>(b) * img_pixels, h, w,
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
  rec.case_id = "cw27_rle2d_enc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",H=" + std::to_string(h) +
                   ",W=" + std::to_string(w);
  rec.denom_type = "pixel";
  rec.denom_count = static_cast<uint64_t>(total_pixels);
  rec.flops = static_cast<double>(total_pixels);
  rec.bytes_moved = static_cast<double>(in_bytes) +
                    static_cast<double>(total_out_words * sizeof(int32_t)) +
                    static_cast<double>(lens_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "thread-per-image batched 2D RLE encode (row width <= 32)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
