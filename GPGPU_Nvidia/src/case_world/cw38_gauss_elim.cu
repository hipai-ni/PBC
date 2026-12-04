// ============================================================================
// File: backends/gpu_nv/case_world/cw38_gauss_elim.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 38: 4x4 Gauss-Jordan Elimination
//     with partial pivoting (FP32).
//     Links directly against app/case_world/38_gaussian_elim/cw38_gaussian_elim.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int gaussian_elim4(const float A[4][4], const float b[4], float x[4]);
}

__global__ void cw38_gauss_elim_kernel(const float* __restrict__ A_all,
                                       const float* __restrict__ b_all,
                                       float* __restrict__ x_all,
                                       int32_t* __restrict__ status_all,
                                       int batch, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int s = tid; s < batch; s += stride) {
    const float* A = A_all + static_cast<size_t>(s) * 16;
    const float* b = b_all + static_cast<size_t>(s) * 4;
    float* x = x_all + static_cast<size_t>(s) * 4;

    float M[4][5];
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        M[i][j] = A[i * 4 + j];
      }
      M[i][4] = b[i];
    }

    int singular = 0;
    for (int k = 0; k < 4; ++k) {
      int piv = k;
      for (int i = k + 1; i < 4; ++i) {
        if (fabsf(M[i][k]) > fabsf(M[piv][k])) {
          piv = i;
        }
      }
      if (fabsf(M[piv][k]) < 1e-8f) {
        singular = 1;
        break;
      }
      if (piv != k) {
        for (int j = k; j < 5; ++j) {
          float t = M[k][j];
          M[k][j] = M[piv][j];
          M[piv][j] = t;
        }
      }
      float diag = M[k][k];
      for (int j = k; j < 5; ++j) {
        M[k][j] /= diag;
      }
      for (int i = 0; i < 4; ++i) {
        if (i == k) continue;
        float f = M[i][k];
        for (int j = k; j < 5; ++j) {
          M[i][j] -= f * M[k][j];
        }
      }
    }

    if (singular) {
      status_all[s] = -1;
      for (int i = 0; i < 4; ++i) x[i] = 0.0f;
    } else {
      status_all[s] = 0;
      for (int i = 0; i < 4; ++i) x[i] = M[i][4];
    }
  }
}

static constexpr int CW38_SMEM_THREADS = 256;
static constexpr int CW38_SMEM_BATCH = 256;
static constexpr int CW38_SMEM_REPS = 64;

__global__ void cw38_gauss_elim_smem_kernel(const float* __restrict__ A_all,
                                            const float* __restrict__ b_all,
                                            float* __restrict__ x_all,
                                            int32_t* __restrict__ status_all,
                                            uint64_t* __restrict__ d_cyc) {
  // Transposed layout [elem][BATCH] for zero bank conflicts:
  // 16*256*4 (16KB) + 4*256*4*2 (8KB) + 256*4 (1KB) = 25KB <= 48KB
  __shared__ float s_A[16][CW38_SMEM_BATCH];
  __shared__ float s_b[4][CW38_SMEM_BATCH];
  __shared__ float s_x[4][CW38_SMEM_BATCH];
  __shared__ int32_t s_status[CW38_SMEM_BATCH];

  const int tid = threadIdx.x;
  const float* g_A = A_all + static_cast<size_t>(tid) * 16;
  const float* g_b = b_all + static_cast<size_t>(tid) * 4;
  for (int i = 0; i < 16; ++i) s_A[i][tid] = g_A[i];
  for (int i = 0; i < 4; ++i) s_b[i][tid] = g_b[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW38_SMEM_REPS; ++rep) {
    float b_delta =
        (rep < CW38_SMEM_REPS - 1) ? (0.01f * static_cast<float>(rep + 1)) : 0.0f;
    float M[4][5];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        M[i][j] = s_A[i * 4 + j][tid];
      }
      M[i][4] = s_b[i][tid] + b_delta;
    }

    int singular = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int piv = k;
#pragma unroll
      for (int i = k + 1; i < 4; ++i) {
        if (fabsf(M[i][k]) > fabsf(M[piv][k])) {
          piv = i;
        }
      }
      if (fabsf(M[piv][k]) < 1e-8f) {
        singular = 1;
        break;
      }
      if (piv != k) {
#pragma unroll
        for (int j = k; j < 5; ++j) {
          float t = M[k][j];
          M[k][j] = M[piv][j];
          M[piv][j] = t;
        }
      }
      float inv_d = __frcp_rn(M[k][k]);
#pragma unroll
      for (int j = k; j < 5; ++j) {
        M[k][j] *= inv_d;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i != k) {
          float f = M[i][k];
#pragma unroll
          for (int j = k; j < 5; ++j) {
            M[i][j] = fmaf(-f, M[k][j], M[i][j]);
          }
        }
      }
    }

    s_status[tid] = singular ? -1 : 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_x[i][tid] = singular ? 0.0f : M[i][4];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  float* g_x = x_all + static_cast<size_t>(tid) * 4;
  for (int i = 0; i < 4; ++i) g_x[i] = s_x[i][tid];
  status_all[tid] = s_status[tid];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw38_gauss_elim (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW38_SMEM_BATCH;
    constexpr size_t a_elems = static_cast<size_t>(batch) * 16;
    constexpr size_t b_elems = static_cast<size_t>(batch) * 4;

    std::vector<float> h_A(a_elems);
    std::vector<float> h_b(b_elems);
    std::vector<float> h_x(b_elems, 0.0f);
    std::vector<int32_t> h_status(batch, 0);

    const float ref_A[16] = {
        0.0f,  2.0f, -4.0f,  1.0f,
        2.0f,  1.0f,  2.0f, -1.0f,
        1.0f, -1.0f,  0.0f,  2.0f,
        3.0f,  0.5f,  2.0f,  1.0f
    };
    const float ref_b[4] = {-3.0f, -2.0f, 9.0f, 6.0f};
    const float singular_A[16] = {
        1.0f, 0.0f, 2.0f, 1.0f,
        2.0f, 0.0f, 4.0f, 2.0f,
        0.0f, 1.0f, 1.0f, 0.0f,
        1.0f, 1.0f, 0.0f, 1.0f
    };

    for (int s = 0; s < batch; ++s) {
      float* A = h_A.data() + static_cast<size_t>(s) * 16;
      float* b = h_b.data() + static_cast<size_t>(s) * 4;
      if (s == 0) {
        std::memcpy(A, ref_A, sizeof(ref_A));
        std::memcpy(b, ref_b, sizeof(ref_b));
      } else if (s == 31) {
        std::memcpy(A, singular_A, sizeof(singular_A));
        std::memcpy(b, ref_b, sizeof(ref_b));
      } else {
        int rot = s & 3;
        for (int i = 0; i < 4; ++i) {
          int src_r = (i + rot) & 3;
          for (int j = 0; j < 4; ++j) {
            float off = 0.125f * static_cast<float>(((s * 7 + i * 5 + j * 3) % 9) - 4);
            A[i * 4 + j] = (src_r == j) ? (5.0f + 0.25f * static_cast<float>((s + j) % 7)) : off;
          }
          b[i] = static_cast<float>(((s + i * 3) % 11) - 5) * 0.5f + 1.0f;
        }
      }
    }

    float *d_A = nullptr, *d_b = nullptr, *d_x = nullptr;
    int32_t* d_status = nullptr;
    uint64_t* d_cyc = nullptr;
    constexpr size_t a_bytes = a_elems * sizeof(float);
    constexpr size_t b_bytes = b_elems * sizeof(float);
    constexpr size_t st_bytes = static_cast<size_t>(batch) * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&d_A, a_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_status, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), a_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw38_gauss_elim_smem_kernel<<<1, CW38_SMEM_THREADS>>>(d_A, d_b, d_x, d_status, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_x.data(), d_x, b_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, st_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = b_elems + static_cast<size_t>(batch);
    if (cli.verify) {
      const double tol = 1e-4;
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch) * 5;
      for (int s = 0; s < batch; ++s) {
        float ref_A4[4][4];
        float ref_b4[4];
        float ref_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        std::memcpy(ref_A4, h_A.data() + static_cast<size_t>(s) * 16, sizeof(ref_A4));
        std::memcpy(ref_b4, h_b.data() + static_cast<size_t>(s) * 4, sizeof(ref_b4));
        int ref_st = gaussian_elim4(ref_A4, ref_b4, ref_x4);
        if (h_status[s] != ref_st) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
          continue;
        }
        if (ref_st == 0) {
          const float* got = h_x.data() + static_cast<size_t>(s) * 4;
          for (int i = 0; i < 4; ++i) {
            double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_x4[i]));
            double rel = diff / (std::fabs(static_cast<double>(ref_x4[i])) + 1e-12);
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
            if (rel > vs.max_rel_err) vs.max_rel_err = rel;
            if (diff > tol) ++vs.mismatch_count;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw38_gauss_elim";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",4x4,reps=" +
                     std::to_string(CW38_SMEM_REPS);
    rec.denom_type = "system";
    rec.denom_count = static_cast<uint64_t>(CW38_SMEM_REPS) *
                      static_cast<uint64_t>(batch);
    rec.flops = 98.0 * static_cast<double>(rec.denom_count);
    rec.bytes_moved = static_cast<double>(CW38_SMEM_REPS) *
                      static_cast<double>(a_bytes + 2 * b_bytes + st_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW38_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 25KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
  } else if (cli.tier == "sm1") {
    batch = 4096;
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

  const size_t a_elems = static_cast<size_t>(batch) * 16;
  const size_t b_elems = static_cast<size_t>(batch) * 4;

  std::vector<float> h_A(a_elems);
  std::vector<float> h_b(b_elems);
  std::vector<float> h_x(b_elems, 0.0f);
  std::vector<int32_t> h_status(batch, 0);

  const float ref_A[16] = {
      0.0f,  2.0f, -4.0f,  1.0f,
      2.0f,  1.0f,  2.0f, -1.0f,
      1.0f, -1.0f,  0.0f,  2.0f,
      3.0f,  0.5f,  2.0f,  1.0f
  };
  const float ref_b[4] = {-3.0f, -2.0f, 9.0f, 6.0f};
  const float singular_A[16] = {
      1.0f, 0.0f, 2.0f, 1.0f,
      2.0f, 0.0f, 4.0f, 2.0f,
      0.0f, 1.0f, 1.0f, 0.0f,
      1.0f, 1.0f, 0.0f, 1.0f
  };

  for (int s = 0; s < batch; ++s) {
    float* A = h_A.data() + static_cast<size_t>(s) * 16;
    float* b = h_b.data() + static_cast<size_t>(s) * 4;
    if (s == 0) {
      std::memcpy(A, ref_A, sizeof(ref_A));
      std::memcpy(b, ref_b, sizeof(ref_b));
    } else if (s == 31) {
      // Exercise singular matrix return (-1) inside the verified sample.
      std::memcpy(A, singular_A, sizeof(singular_A));
      std::memcpy(b, ref_b, sizeof(ref_b));
    } else {
      // Well-conditioned diagonally dominant 4x4 system with row permutation to exercise pivoting.
      int rot = s & 3;
      for (int i = 0; i < 4; ++i) {
        int src_r = (i + rot) & 3;
        for (int j = 0; j < 4; ++j) {
          float off = 0.125f * static_cast<float>(((s * 7 + i * 5 + j * 3) % 9) - 4);
          A[i * 4 + j] = (src_r == j) ? (5.0f + 0.25f * static_cast<float>((s + j) % 7)) : off;
        }
        b[i] = static_cast<float>(((s + i * 3) % 11) - 5) * 0.5f + 1.0f;
      }
    }
  }

  float *d_A = nullptr, *d_b = nullptr, *d_x = nullptr;
  int32_t* d_status = nullptr;
  size_t a_bytes = a_elems * sizeof(float);
  size_t b_bytes = b_elems * sizeof(float);
  size_t st_bytes = static_cast<size_t>(batch) * sizeof(int32_t);

  CUDA_CHECK(cudaMalloc(&d_A, a_bytes));
  CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_x, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_status, st_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 128) ? ((batch + 31) / 32 * 32) : 128;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw38_gauss_elim_kernel<<<blocks, threads>>>(d_A, d_b, d_x, d_status, batch, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_x.data(), d_x, b_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, st_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = b_elems + static_cast<size_t>(batch);
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    const double tol = 1e-4;
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * 5;

    for (int s = 0; s < verify_batch; ++s) {
      float ref_A4[4][4];
      float ref_b4[4];
      float ref_x4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      std::memcpy(ref_A4, h_A.data() + static_cast<size_t>(s) * 16, sizeof(ref_A4));
      std::memcpy(ref_b4, h_b.data() + static_cast<size_t>(s) * 4, sizeof(ref_b4));
      int ref_st = gaussian_elim4(ref_A4, ref_b4, ref_x4);
      if (h_status[s] != ref_st) {
        ++vs.mismatch_count;
        vs.max_abs_err = 1.0;
        continue;
      }
      if (ref_st == 0) {
        const float* got = h_x.data() + static_cast<size_t>(s) * 4;
        for (int i = 0; i < 4; ++i) {
          double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_x4[i]));
          double rel = diff / (std::fabs(static_cast<double>(ref_x4[i])) + 1e-12);
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          if (rel > vs.max_rel_err) vs.max_rel_err = rel;
          if (diff > tol) ++vs.mismatch_count;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_status));

  BenchRecord rec;
  rec.case_id = "cw38_gauss_elim";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",4x4";
  rec.denom_type = "system";
  rec.denom_count = static_cast<uint64_t>(batch);
  // 4x4 Gauss-Jordan: sum_{k=0..3} ((5-k) divs + 3*(5-k)*2 FMA ops) = 14 + 84 = 98 FLOPs/system
  rec.flops = 98.0 * static_cast<double>(batch);
  rec.bytes_moved = static_cast<double>(a_bytes + 2 * b_bytes + st_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched 4x4 Gauss-Jordan with partial pivoting (1 thread/system); FP32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
