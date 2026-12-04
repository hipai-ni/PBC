// ============================================================================
// File: backends/gpu_nv/case_world/cw35_bpc.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 35: Bit-Plane Compression (BPC)
//     Delta-BitPlane-XOR (DBX) stage (int32).
//     Links directly against app/case_world/35_bitplane_compression/cw35_bitplane_compression.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void bpc_dbx_planes(const int32_t* x, int32_t n, int32_t nplane,
                    uint32_t* dbx_out);
void bpc_dbx_stats(const int32_t* x, int32_t n, int32_t nplane,
                   int32_t* nzero, int32_t* xor_acc);
}

__global__ void cw35_bpc_kernel(const int32_t* __restrict__ x_all,
                                uint32_t* __restrict__ dbx_all,
                                int32_t* __restrict__ nzero_out,
                                int32_t* __restrict__ xor_acc_out,
                                int batch, int32_t n, int32_t nplane,
                                uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  if (n <= 0 || n > 32 || nplane <= 0 || nplane > 32) return;

  for (int b = tid; b < batch; b += stride) {
    const int32_t* x = x_all + static_cast<size_t>(b) * n;
    uint32_t* dbx_out = dbx_all + static_cast<size_t>(b) * nplane;

    int32_t d[32];
    uint32_t bp[32];

    d[0] = x[0];
    for (int32_t i = 1; i < n; ++i) {
      d[i] = static_cast<int32_t>(static_cast<uint32_t>(x[i]) -
                                  static_cast<uint32_t>(x[i - 1]));
    }
    for (int32_t p = 0; p < nplane; ++p) {
      uint32_t v = 0u;
      for (int32_t i = 0; i < n; ++i) {
        if ((static_cast<uint32_t>(d[i]) >> p) & 1u) {
          v |= (1u << i);
        }
      }
      bp[p] = v;
    }

    uint32_t top = bp[nplane - 1];
    dbx_out[nplane - 1] = top;
    int32_t nz = (top == 0u) ? 1 : 0;
    uint32_t xa = top;
    for (int32_t p = nplane - 2; p >= 0; --p) {
      uint32_t val = bp[p] ^ bp[p + 1];
      dbx_out[p] = val;
      if (val == 0u) ++nz;
      xa ^= val;
    }
    nzero_out[b] = nz;
    xor_acc_out[b] = static_cast<int32_t>(xa);
  }
}

static constexpr int CW35_SMEM_THREADS = 256;
static constexpr int CW35_SMEM_BATCH = 256;
static constexpr int CW35_SMEM_N = 12;
static constexpr int CW35_SMEM_NPLANE = 32;
static constexpr int CW35_SMEM_REPS = 64;

__global__ void cw35_bpc_smem_kernel(const int32_t* __restrict__ x_all,
                                     uint32_t* __restrict__ dbx_all,
                                     int32_t* __restrict__ nzero_out,
                                     int32_t* __restrict__ xor_acc_out,
                                     uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 12*256*4 (12KB) + 32*256*4 (32KB) + 256*4*2 (2KB) = 46KB <= 48KB
  __shared__ int32_t s_x[CW35_SMEM_N][CW35_SMEM_BATCH];
  __shared__ uint32_t s_dbx[CW35_SMEM_NPLANE][CW35_SMEM_BATCH];
  __shared__ int32_t s_nzero[CW35_SMEM_BATCH];
  __shared__ int32_t s_xor_acc[CW35_SMEM_BATCH];

  const int tid = threadIdx.x;
  const int32_t* g_x = x_all + static_cast<size_t>(tid) * CW35_SMEM_N;
  for (int i = 0; i < CW35_SMEM_N; ++i) {
    s_x[i][tid] = g_x[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW35_SMEM_REPS; ++rep) {
    uint32_t delta = static_cast<uint32_t>(CW35_SMEM_REPS - 1 - rep);
    uint32_t d[CW35_SMEM_N];
    uint32_t bp[CW35_SMEM_NPLANE];

    uint32_t x_prev = static_cast<uint32_t>(s_x[0][tid]);
    d[0] = x_prev + delta;
#pragma unroll
    for (int32_t i = 1; i < CW35_SMEM_N; ++i) {
      uint32_t x_cur = static_cast<uint32_t>(s_x[i][tid]);
      d[i] = x_cur - x_prev;
      x_prev = x_cur;
    }
#pragma unroll
    for (int32_t p = 0; p < CW35_SMEM_NPLANE; ++p) {
      uint32_t v = 0u;
#pragma unroll
      for (int32_t i = 0; i < CW35_SMEM_N; ++i) {
        v |= (((d[i] >> p) & 1u) << i);
      }
      bp[p] = v;
    }

    uint32_t top = bp[CW35_SMEM_NPLANE - 1];
    s_dbx[CW35_SMEM_NPLANE - 1][tid] = top;
    int32_t nz = (top == 0u) ? 1 : 0;
    uint32_t xa = top;
#pragma unroll
    for (int32_t p = CW35_SMEM_NPLANE - 2; p >= 0; --p) {
      uint32_t val = bp[p] ^ bp[p + 1];
      s_dbx[p][tid] = val;
      nz += (val == 0u) ? 1 : 0;
      xa ^= val;
    }
    s_nzero[tid] = nz;
    s_xor_acc[tid] = static_cast<int32_t>(xa);
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  uint32_t* g_dbx = dbx_all + static_cast<size_t>(tid) * CW35_SMEM_NPLANE;
  for (int p = 0; p < CW35_SMEM_NPLANE; ++p) {
    g_dbx[p] = s_dbx[p][tid];
  }
  nzero_out[tid] = s_nzero[tid];
  xor_acc_out[tid] = s_xor_acc[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int n_override = -1;
  int nplane_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--nplane" && i + 1 < argc) {
      nplane_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw35_bpc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW35_SMEM_BATCH;
    constexpr int32_t n = CW35_SMEM_N;
    constexpr int32_t nplane = CW35_SMEM_NPLANE;
    constexpr size_t total_words = static_cast<size_t>(batch) * static_cast<size_t>(n);
    constexpr size_t total_planes = static_cast<size_t>(batch) * static_cast<size_t>(nplane);

    std::vector<int32_t> h_x(total_words);
    std::vector<uint32_t> h_dbx(total_planes, 0u);
    std::vector<int32_t> h_nzero(batch, 0);
    std::vector<int32_t> h_xor_acc(batch, 0);

    for (int b = 0; b < batch; ++b) {
      int32_t base = 100 + (b % 1024) * 3;
      for (int32_t i = 0; i < n; ++i) {
        int32_t step = i + ((b + i) % 5) - 2;
        h_x[static_cast<size_t>(b) * n + i] = base + step;
      }
    }

    int32_t *d_x = nullptr, *d_nzero = nullptr, *d_xor_acc = nullptr;
    uint32_t* d_dbx = nullptr;
    uint64_t* d_cyc = nullptr;
    constexpr size_t in_bytes = total_words * sizeof(int32_t);
    constexpr size_t dbx_bytes = total_planes * sizeof(uint32_t);
    constexpr size_t stat_bytes = static_cast<size_t>(batch) * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_dbx, dbx_bytes));
    CUDA_CHECK(cudaMalloc(&d_nzero, stat_bytes));
    CUDA_CHECK(cudaMalloc(&d_xor_acc, stat_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us(
        [&]() { CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice)); });

    auto launch_smem = [&]() {
      cw35_bpc_smem_kernel<<<1, CW35_SMEM_THREADS>>>(d_x, d_dbx, d_nzero, d_xor_acc, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_dbx.data(), d_dbx, dbx_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_nzero.data(), d_nzero, stat_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_xor_acc.data(), d_xor_acc, stat_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_planes + static_cast<size_t>(batch) * 2;
    if (cli.verify) {
      std::vector<uint32_t> ref_dbx(nplane, 0u);
      vs.mode = "full";
      vs.checked_elements = vs.total_elements;
      for (int b = 0; b < batch; ++b) {
        const int32_t* xb = h_x.data() + static_cast<size_t>(b) * n;
        int32_t ref_nz = 0, ref_xa = 0;
        bpc_dbx_planes(xb, n, nplane, ref_dbx.data());
        bpc_dbx_stats(xb, n, nplane, &ref_nz, &ref_xa);
        const uint32_t* got = h_dbx.data() + static_cast<size_t>(b) * nplane;
        for (int32_t p = 0; p < nplane; ++p) {
          if (got[p] != ref_dbx[p]) {
            ++vs.mismatch_count;
            vs.max_abs_err = 1.0;
          }
        }
        if (h_nzero[b] != ref_nz || h_xor_acc[b] != ref_xa) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_dbx));
    CUDA_CHECK(cudaFree(d_nzero));
    CUDA_CHECK(cudaFree(d_xor_acc));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw35_bpc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",P=" + std::to_string(nplane) + ",reps=" +
                     std::to_string(CW35_SMEM_REPS);
    rec.denom_type = "word";
    rec.denom_count = static_cast<uint64_t>(CW35_SMEM_REPS) *
                      static_cast<uint64_t>(total_words);
    rec.flops = 0.0;
    rec.bytes_moved = static_cast<double>(CW35_SMEM_REPS) *
                      static_cast<double>(in_bytes + dbx_bytes + 2 * stat_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW35_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 46KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int32_t n = 8;
  int32_t nplane = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 8;
    nplane = 32;
  } else if (cli.tier == "sm1") {
    batch = 4096;
    n = 16;
    nplane = 32;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 262144;
    n = 16;
    nplane = 32;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 16384;
    n = (n_override > 0) ? n_override : 16;
    nplane = (nplane_override > 0) ? nplane_override : 32;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  if (nplane_override > 0) nplane = nplane_override;
  if (n > 32) n = 32;
  if (nplane > 32) nplane = 32;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_words = static_cast<size_t>(batch) * static_cast<size_t>(n);
  const size_t total_planes = static_cast<size_t>(batch) * static_cast<size_t>(nplane);

  std::vector<int32_t> h_x(total_words);
  std::vector<uint32_t> h_dbx(total_planes, 0u);
  std::vector<int32_t> h_nzero(batch, 0);
  std::vector<int32_t> h_xor_acc(batch, 0);

  for (int b = 0; b < batch; ++b) {
    int32_t base = (b == 0 && n == 8) ? 100 : (100 + (b % 1024) * 3);
    for (int32_t i = 0; i < n; ++i) {
      int32_t step = (b == 0 && n == 8) ? i : (i + ((b + i) % 5) - 2);
      h_x[static_cast<size_t>(b) * n + i] = base + step;
    }
  }

  int32_t *d_x = nullptr, *d_nzero = nullptr, *d_xor_acc = nullptr;
  uint32_t* d_dbx = nullptr;
  size_t in_bytes = total_words * sizeof(int32_t);
  size_t dbx_bytes = total_planes * sizeof(uint32_t);
  size_t stat_bytes = static_cast<size_t>(batch) * sizeof(int32_t);

  CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_dbx, dbx_bytes));
  CUDA_CHECK(cudaMalloc(&d_nzero, stat_bytes));
  CUDA_CHECK(cudaMalloc(&d_xor_acc, stat_bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice)); });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw35_bpc_kernel<<<blocks, threads>>>(d_x, d_dbx, d_nzero, d_xor_acc, batch,
                                         n, nplane, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_dbx.data(), d_dbx, dbx_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nzero.data(), d_nzero, stat_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xor_acc.data(), d_xor_acc, stat_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_planes + static_cast<size_t>(batch) * 2;
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    std::vector<uint32_t> ref_dbx(nplane, 0u);
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * (static_cast<size_t>(nplane) + 2);

    for (int b = 0; b < verify_batch; ++b) {
      const int32_t* xb = h_x.data() + static_cast<size_t>(b) * n;
      int32_t ref_nz = 0, ref_xa = 0;
      bpc_dbx_planes(xb, n, nplane, ref_dbx.data());
      bpc_dbx_stats(xb, n, nplane, &ref_nz, &ref_xa);
      const uint32_t* got = h_dbx.data() + static_cast<size_t>(b) * nplane;
      for (int32_t p = 0; p < nplane; ++p) {
        if (got[p] != ref_dbx[p]) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
        }
      }
      if (h_nzero[b] != ref_nz || h_xor_acc[b] != ref_xa) {
        ++vs.mismatch_count;
        vs.max_abs_err = 1.0;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_dbx));
  CUDA_CHECK(cudaFree(d_nzero));
  CUDA_CHECK(cudaFree(d_xor_acc));

  BenchRecord rec;
  rec.case_id = "cw35_bpc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                   ",P=" + std::to_string(nplane);
  rec.denom_type = "word";
  rec.denom_count = static_cast<uint64_t>(total_words);
  rec.flops = 0.0;
  rec.bytes_moved = static_cast<double>(in_bytes + dbx_bytes + 2 * stat_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched BPC Delta-BitPlane-XOR + stats (1 thread/block); INT32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
