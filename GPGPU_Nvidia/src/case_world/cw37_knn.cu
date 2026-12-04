// ============================================================================
// File: backends/gpu_nv/case_world/cw37_knn.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 37: 2D k-Nearest Neighbors (int32).
//     Links directly against app/case_world/37_NearestNeigh/cw37_NearestNeigh.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
int32_t nn_topk(const int32_t* px, const int32_t* py, int32_t n,
                int32_t qx, int32_t qy, int32_t k, int32_t* out_idx);
}

static constexpr int32_t CW37_MAX_N = 64;

__global__ void cw37_knn_kernel(const int32_t* __restrict__ px_all,
                                const int32_t* __restrict__ py_all,
                                const int32_t* __restrict__ qx_all,
                                const int32_t* __restrict__ qy_all,
                                int32_t* __restrict__ out_idx_all,
                                int32_t* __restrict__ out_cnt_all,
                                int batch, int32_t n, int32_t k,
                                uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  int32_t eff_n = (n > CW37_MAX_N) ? CW37_MAX_N : n;
  int32_t eff_k = (k > eff_n) ? eff_n : k;

  for (int b = tid; b < batch; b += stride) {
    if (eff_n <= 0 || eff_k <= 0) {
      out_cnt_all[b] = 0;
      continue;
    }
    const int32_t* px = px_all + static_cast<size_t>(b) * n;
    const int32_t* py = py_all + static_cast<size_t>(b) * n;
    int32_t* out_idx = out_idx_all + static_cast<size_t>(b) * k;
    int32_t qx = qx_all[b];
    int32_t qy = qy_all[b];

    uint8_t used[CW37_MAX_N];
    for (int32_t i = 0; i < eff_n; ++i) used[i] = 0u;

    int32_t emitted = 0;
    for (int32_t pass = 0; pass < eff_k; ++pass) {
      int32_t best_i = -1;
      int32_t best_d = 0;
      for (int32_t i = 0; i < eff_n; ++i) {
        if (used[i]) continue;
        uint32_t dx = static_cast<uint32_t>(px[i]) - static_cast<uint32_t>(qx);
        uint32_t dy = static_cast<uint32_t>(py[i]) - static_cast<uint32_t>(qy);
        int32_t d = static_cast<int32_t>(dx * dx + dy * dy);
        if (best_i < 0 || d < best_d || (d == best_d && i < best_i)) {
          best_d = d;
          best_i = i;
        }
      }
      if (best_i < 0) break;
      used[best_i] = 1u;
      out_idx[emitted++] = best_i;
    }
    out_cnt_all[b] = emitted;
  }
}

static constexpr int CW37_SMEM_THREADS = 256;
static constexpr int CW37_SMEM_BATCH = 256;
static constexpr int CW37_SMEM_N = 16;
static constexpr int CW37_SMEM_K = 4;
static constexpr int CW37_SMEM_REPS = 32;

__global__ void cw37_knn_smem_kernel(const int32_t* __restrict__ px_all,
                                     const int32_t* __restrict__ py_all,
                                     const int32_t* __restrict__ qx_all,
                                     const int32_t* __restrict__ qy_all,
                                     int32_t* __restrict__ out_idx_all,
                                     int32_t* __restrict__ out_cnt_all,
                                     uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 16*256*4*2 (32KB) + 256*4*3 (3KB) + 4*256*4 (4KB) = 39KB <= 48KB
  __shared__ int32_t s_px[CW37_SMEM_N][CW37_SMEM_BATCH];
  __shared__ int32_t s_py[CW37_SMEM_N][CW37_SMEM_BATCH];
  __shared__ int32_t s_qx[CW37_SMEM_BATCH];
  __shared__ int32_t s_qy[CW37_SMEM_BATCH];
  __shared__ int32_t s_out_idx[CW37_SMEM_K][CW37_SMEM_BATCH];
  __shared__ int32_t s_out_cnt[CW37_SMEM_BATCH];

  const int tid = threadIdx.x;
  const int32_t* g_px = px_all + static_cast<size_t>(tid) * CW37_SMEM_N;
  const int32_t* g_py = py_all + static_cast<size_t>(tid) * CW37_SMEM_N;
  for (int i = 0; i < CW37_SMEM_N; ++i) {
    s_px[i][tid] = g_px[i];
    s_py[i][tid] = g_py[i];
  }
  s_qx[tid] = qx_all[tid];
  s_qy[tid] = qy_all[tid];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW37_SMEM_REPS; ++rep) {
    int32_t q_delta = (rep < CW37_SMEM_REPS - 1) ? (rep + 1) : 0;
    int32_t qx = s_qx[tid] + q_delta;
    int32_t qy = s_qy[tid] - q_delta;

    // Precompute all 16 distances once in registers (4x fewer SMEM reads, zero local spill)
    int32_t dist[CW37_SMEM_N];
#pragma unroll
    for (int32_t i = 0; i < CW37_SMEM_N; ++i) {
      uint32_t dx = static_cast<uint32_t>(s_px[i][tid]) - static_cast<uint32_t>(qx);
      uint32_t dy = static_cast<uint32_t>(s_py[i][tid]) - static_cast<uint32_t>(qy);
      dist[i] = static_cast<int32_t>(dx * dx + dy * dy);
    }

    uint32_t used_mask = 0u;
#pragma unroll
    for (int32_t pass = 0; pass < CW37_SMEM_K; ++pass) {
      int32_t best_i = -1;
      int32_t best_d = 0;
#pragma unroll
      for (int32_t i = 0; i < CW37_SMEM_N; ++i) {
        bool avail = ((used_mask & (1u << i)) == 0u);
        int32_t d = dist[i];
        bool better = avail && (best_i < 0 || d < best_d || (d == best_d && i < best_i));
        if (better) {
          best_d = d;
          best_i = i;
        }
      }
      used_mask |= (1u << best_i);
      s_out_idx[pass][tid] = best_i;
    }
    s_out_cnt[tid] = CW37_SMEM_K;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  int32_t* g_out = out_idx_all + static_cast<size_t>(tid) * CW37_SMEM_K;
  for (int i = 0; i < CW37_SMEM_K; ++i) {
    g_out[i] = s_out_idx[i][tid];
  }
  out_cnt_all[tid] = s_out_cnt[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int n_override = -1;
  int k_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw37_knn (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW37_SMEM_BATCH;
    constexpr int32_t n = CW37_SMEM_N;
    constexpr int32_t k = CW37_SMEM_K;
    constexpr size_t total_points = static_cast<size_t>(batch) * static_cast<size_t>(n);
    constexpr size_t total_out = static_cast<size_t>(batch) * static_cast<size_t>(k);

    std::vector<int32_t> h_px(total_points);
    std::vector<int32_t> h_py(total_points);
    std::vector<int32_t> h_qx(batch);
    std::vector<int32_t> h_qy(batch);
    std::vector<int32_t> h_out_idx(total_out, 0);
    std::vector<int32_t> h_out_cnt(batch, 0);

    for (int b = 0; b < batch; ++b) {
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x517CC1B7u;
      h_qx[b] = static_cast<int32_t>(st & 0xFFu) - 128;
      h_qy[b] = static_cast<int32_t>((st >> 8) & 0xFFu) - 128;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        h_px[static_cast<size_t>(b) * n + i] = static_cast<int32_t>((st >> 16) & 0x1FFu) - 256;
        st = st * 1664525u + 1013904223u;
        h_py[static_cast<size_t>(b) * n + i] = static_cast<int32_t>((st >> 16) & 0x1FFu) - 256;
      }
    }

    int32_t *d_px = nullptr, *d_py = nullptr, *d_qx = nullptr, *d_qy = nullptr;
    int32_t *d_out_idx = nullptr, *d_out_cnt = nullptr;
    uint64_t* d_cyc = nullptr;
    constexpr size_t pts_bytes = total_points * sizeof(int32_t);
    constexpr size_t q_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    constexpr size_t out_bytes = total_out * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&d_px, pts_bytes));
    CUDA_CHECK(cudaMalloc(&d_py, pts_bytes));
    CUDA_CHECK(cudaMalloc(&d_qx, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_qy, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_idx, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_px, h_px.data(), pts_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_py, h_py.data(), pts_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_qx, h_qx.data(), q_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_qy, h_qy.data(), q_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw37_knn_smem_kernel<<<1, CW37_SMEM_THREADS>>>(d_px, d_py, d_qx, d_qy,
                                                     d_out_idx, d_out_cnt, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out_idx.data(), d_out_idx, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out_cnt.data(), d_out_cnt, q_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_out;
    if (cli.verify) {
      std::vector<int32_t> ref_idx(k, 0);
      vs.mode = "full";
      vs.checked_elements = total_out;
      for (int b = 0; b < batch; ++b) {
        int32_t ref_cnt = nn_topk(h_px.data() + static_cast<size_t>(b) * n,
                                  h_py.data() + static_cast<size_t>(b) * n,
                                  n, h_qx[b], h_qy[b], k, ref_idx.data());
        if (h_out_cnt[b] != ref_cnt) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
          continue;
        }
        const int32_t* got = h_out_idx.data() + static_cast<size_t>(b) * k;
        for (int32_t j = 0; j < ref_cnt; ++j) {
          if (got[j] != ref_idx[j]) {
            ++vs.mismatch_count;
            double diff = std::fabs(static_cast<double>(got[j]) -
                                    static_cast<double>(ref_idx[j]));
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_px));
    CUDA_CHECK(cudaFree(d_py));
    CUDA_CHECK(cudaFree(d_qx));
    CUDA_CHECK(cudaFree(d_qy));
    CUDA_CHECK(cudaFree(d_out_idx));
    CUDA_CHECK(cudaFree(d_out_cnt));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw37_knn";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",K=" + std::to_string(k) + ",reps=" +
                     std::to_string(CW37_SMEM_REPS);
    rec.denom_type = "point";
    rec.denom_count = static_cast<uint64_t>(CW37_SMEM_REPS) *
                      static_cast<uint64_t>(total_points);
    rec.flops = 5.0 * static_cast<double>(CW37_SMEM_REPS) *
                static_cast<double>(batch) * static_cast<double>(k) *
                static_cast<double>(n);
    rec.bytes_moved = static_cast<double>(CW37_SMEM_REPS) *
                      static_cast<double>(2 * pts_bytes + 3 * q_bytes + out_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW37_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 32 reps, 39KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int32_t n = 19;
  int32_t k = 5;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 19;
    k = 5;
  } else if (cli.tier == "sm1") {
    batch = 1024;
    n = 64;
    k = 8;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    n = 64;
    k = 8;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    n = (n_override > 0) ? n_override : 64;
    k = (k_override > 0) ? k_override : 8;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  if (k_override > 0) k = k_override;
  if (n > CW37_MAX_N) n = CW37_MAX_N;
  if (k > n) k = n;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_points = static_cast<size_t>(batch) * static_cast<size_t>(n);
  const size_t total_out = static_cast<size_t>(batch) * static_cast<size_t>(k);

  std::vector<int32_t> h_px(total_points);
  std::vector<int32_t> h_py(total_points);
  std::vector<int32_t> h_qx(batch);
  std::vector<int32_t> h_qy(batch);
  std::vector<int32_t> h_out_idx(total_out, 0);
  std::vector<int32_t> h_out_cnt(batch, 0);

  const int32_t ref_px19[19] = {
      10, 3, 1, 7, 2, 5, 0, 8, 4, 9, 6, 11, 12, 13, 14, 15, 16, 17, 18
  };
  for (int b = 0; b < batch; ++b) {
    if (b == 0 && n == 19 && k == 5) {
      h_qx[0] = 0;
      h_qy[0] = 0;
      for (int32_t i = 0; i < 19; ++i) {
        h_px[i] = ref_px19[i];
        h_py[i] = 0;
      }
    } else {
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x517CC1B7u;
      h_qx[b] = static_cast<int32_t>(st & 0xFFu) - 128;
      h_qy[b] = static_cast<int32_t>((st >> 8) & 0xFFu) - 128;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        h_px[static_cast<size_t>(b) * n + i] = static_cast<int32_t>((st >> 16) & 0x1FFu) - 256;
        st = st * 1664525u + 1013904223u;
        h_py[static_cast<size_t>(b) * n + i] = static_cast<int32_t>((st >> 16) & 0x1FFu) - 256;
      }
    }
  }

  int32_t *d_px = nullptr, *d_py = nullptr, *d_qx = nullptr, *d_qy = nullptr;
  int32_t *d_out_idx = nullptr, *d_out_cnt = nullptr;
  size_t pts_bytes = total_points * sizeof(int32_t);
  size_t q_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  size_t out_bytes = total_out * sizeof(int32_t);

  CUDA_CHECK(cudaMalloc(&d_px, pts_bytes));
  CUDA_CHECK(cudaMalloc(&d_py, pts_bytes));
  CUDA_CHECK(cudaMalloc(&d_qx, q_bytes));
  CUDA_CHECK(cudaMalloc(&d_qy, q_bytes));
  CUDA_CHECK(cudaMalloc(&d_out_idx, out_bytes));
  CUDA_CHECK(cudaMalloc(&d_out_cnt, q_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_px, h_px.data(), pts_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_py.data(), pts_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qx, h_qx.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qy, h_qy.data(), q_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw37_knn_kernel<<<blocks, threads>>>(d_px, d_py, d_qx, d_qy, d_out_idx,
                                         d_out_cnt, batch, n, k, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out_idx.data(), d_out_idx, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_cnt.data(), d_out_cnt, q_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_out;
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    std::vector<int32_t> ref_idx(k, 0);
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * static_cast<size_t>(k);

    for (int b = 0; b < verify_batch; ++b) {
      int32_t ref_cnt = nn_topk(h_px.data() + static_cast<size_t>(b) * n,
                                h_py.data() + static_cast<size_t>(b) * n,
                                n, h_qx[b], h_qy[b], k, ref_idx.data());
      if (h_out_cnt[b] != ref_cnt) {
        ++vs.mismatch_count;
        vs.max_abs_err = 1.0;
        continue;
      }
      const int32_t* got = h_out_idx.data() + static_cast<size_t>(b) * k;
      for (int32_t j = 0; j < ref_cnt; ++j) {
        if (got[j] != ref_idx[j]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[j]) -
                                  static_cast<double>(ref_idx[j]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_px));
  CUDA_CHECK(cudaFree(d_py));
  CUDA_CHECK(cudaFree(d_qx));
  CUDA_CHECK(cudaFree(d_qy));
  CUDA_CHECK(cudaFree(d_out_idx));
  CUDA_CHECK(cudaFree(d_out_cnt));

  BenchRecord rec;
  rec.case_id = "cw37_knn";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                   ",K=" + std::to_string(k);
  rec.denom_type = "point";
  rec.denom_count = static_cast<uint64_t>(total_points);
  rec.flops = 5.0 * static_cast<double>(batch) * static_cast<double>(k) *
              static_cast<double>(n);
  rec.bytes_moved = static_cast<double>(2 * pts_bytes + 3 * q_bytes + out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched 2D kNN top-k squared distance (1 thread/query); INT32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
