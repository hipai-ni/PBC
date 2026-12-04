// ============================================================================
// File: backends/gpu_nv/case_world/cw13_dgeev.cu
// Description:
//     CUDA/HIP benchmark for Case World 13 dgeev:
//         Batched Jacobi eigensolver for real symmetric n x n FP32 matrices.
//     Links directly against app/case_world/13_dgeev/cw13_dgeev.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void dgeev(int n, const float* A, float* eigval, float* V);
}

static constexpr int CW13_MAX_N = 8;
static constexpr int CW13_SMEM_THREADS = 256;
static constexpr int CW13_SMEM_BATCH = 256;
static constexpr int CW13_SMEM_N = 3;
static constexpr int CW13_SMEM_NN = CW13_SMEM_N * CW13_SMEM_N;
static constexpr int CW13_SMEM_REPS = 16;

__global__ void cw13_dgeev_smem_kernel(const float* __restrict__ A_all,
                                       float* __restrict__ eig_all,
                                       float* __restrict__ V_all, int reps,
                                       uint64_t* __restrict__ d_cyc) {
  // 256*9*4 (9KB) + 256*3*4 (3KB) + 256*9*4 (9KB) = 21KB (<= 48KB)
  __shared__ float s_A[CW13_SMEM_BATCH * CW13_SMEM_NN];
  __shared__ float s_eig[CW13_SMEM_BATCH * CW13_SMEM_N];
  __shared__ float s_V[CW13_SMEM_BATCH * CW13_SMEM_NN];

  const int tid = threadIdx.x;
  const int total_mat = CW13_SMEM_BATCH * CW13_SMEM_NN;
  for (int i = tid; i < total_mat; i += blockDim.x) {
    s_A[i] = A_all[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  constexpr int n = CW13_SMEM_N;
  constexpr int nn = CW13_SMEM_NN;
  constexpr int max_iter = 50;
  const int a_off = tid * nn;
  const int e_off = tid * n;

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    float B[CW13_SMEM_NN];
    float V[CW13_SMEM_NN];
    float Bp[CW13_SMEM_N];
    float Bq[CW13_SMEM_N];
    const float diag_eps =
        (r < reps - 1) ? (1e-3f * static_cast<float>(reps - 1 - r)) : 0.0f;

#pragma unroll
    for (int k = 0; k < nn; ++k) {
      B[k] = s_A[a_off + k];
    }
#pragma unroll
    for (int i = 0; i < n; ++i) {
      B[i * n + i] += diag_eps;
#pragma unroll
      for (int j = 0; j < n; ++j) {
        V[i * n + j] = (i == j) ? 1.0f : 0.0f;
      }
    }

    for (int iter = 0; iter < max_iter; ++iter) {
      float max_off = 0.0f;
      int p = 0;
      int q = 1;
#pragma unroll
      for (int i = 0; i < n; ++i) {
#pragma unroll
        for (int j = i + 1; j < n; ++j) {
          float a = fabsf(B[i * n + j]);
          if (a > max_off) {
            max_off = a;
            p = i;
            q = j;
          }
        }
      }
      if (max_off < 1e-6f || p == q) {
        break;
      }

      float app = B[p * n + p];
      float aqq = B[q * n + q];
      float apq = B[p * n + q];
      float phi = 0.5f * atan2f(2.0f * apq, app - aqq);
      float s, c;
      sincosf(phi, &s, &c);

#pragma unroll
      for (int i = 0; i < n; ++i) {
        Bp[i] = fmaf(c, B[i * n + p], s * B[i * n + q]);
        Bq[i] = fmaf(-s, B[i * n + p], c * B[i * n + q]);
      }
#pragma unroll
      for (int i = 0; i < n; ++i) {
        B[i * n + p] = Bp[i];
        B[i * n + q] = Bq[i];
      }
#pragma unroll
      for (int j = 0; j < n; ++j) {
        Bp[j] = fmaf(c, B[p * n + j], s * B[q * n + j]);
        Bq[j] = fmaf(-s, B[p * n + j], c * B[q * n + j]);
      }
#pragma unroll
      for (int j = 0; j < n; ++j) {
        B[p * n + j] = Bp[j];
        B[q * n + j] = Bq[j];
      }
      B[p * n + q] = 0.0f;
      B[q * n + p] = 0.0f;

#pragma unroll
      for (int i = 0; i < n; ++i) {
        float vip = V[i * n + p];
        float viq = V[i * n + q];
        V[i * n + p] = fmaf(c, vip, s * viq);
        V[i * n + q] = fmaf(-s, vip, c * viq);
      }
    }

#pragma unroll
    for (int i = 0; i < n; ++i) {
      s_eig[e_off + i] = B[i * n + i];
    }
#pragma unroll
    for (int k = 0; k < nn; ++k) {
      s_V[a_off + k] = V[k];
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  const int total_eig = CW13_SMEM_BATCH * CW13_SMEM_N;
  for (int i = tid; i < total_eig; i += blockDim.x) {
    eig_all[i] = s_eig[i];
  }
  for (int i = tid; i < total_mat; i += blockDim.x) {
    V_all[i] = s_V[i];
  }
}

__global__ void cw13_dgeev_kernel(int batch, int n,
                                  const float* __restrict__ A_all,
                                  float* __restrict__ eig_all,
                                  float* __restrict__ V_all,
                                  uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  const int nn = n * n;
  const int max_iter = 50;

  for (int b = idx; b < batch; b += stride) {
    float B[CW13_MAX_N * CW13_MAX_N];
    float V[CW13_MAX_N * CW13_MAX_N];
    float Bp[CW13_MAX_N];
    float Bq[CW13_MAX_N];

    const float* A = A_all + static_cast<size_t>(b) * nn;
    for (int k = 0; k < nn; ++k) {
      B[k] = A[k];
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        V[i * n + j] = (i == j) ? 1.0f : 0.0f;
      }
    }

    for (int iter = 0; iter < max_iter; ++iter) {
      float max_off = 0.0f;
      int p = 0;
      int q = (n > 1) ? 1 : 0;
      for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
          float a = fabsf(B[i * n + j]);
          if (a > max_off) {
            max_off = a;
            p = i;
            q = j;
          }
        }
      }
      if (max_off < 1e-6f || p == q) {
        break;
      }

      float app = B[p * n + p];
      float aqq = B[q * n + q];
      float apq = B[p * n + q];
      float phi = 0.5f * atan2f(2.0f * apq, app - aqq);
      float c = cosf(phi);
      float s = sinf(phi);

      for (int i = 0; i < n; ++i) {
        Bp[i] = c * B[i * n + p] + s * B[i * n + q];
        Bq[i] = -s * B[i * n + p] + c * B[i * n + q];
      }
      for (int i = 0; i < n; ++i) {
        B[i * n + p] = Bp[i];
        B[i * n + q] = Bq[i];
      }
      for (int j = 0; j < n; ++j) {
        Bp[j] = c * B[p * n + j] + s * B[q * n + j];
        Bq[j] = -s * B[p * n + j] + c * B[q * n + j];
      }
      for (int j = 0; j < n; ++j) {
        B[p * n + j] = Bp[j];
        B[q * n + j] = Bq[j];
      }
      B[p * n + q] = 0.0f;
      B[q * n + p] = 0.0f;

      for (int i = 0; i < n; ++i) {
        float vip = V[i * n + p];
        float viq = V[i * n + q];
        V[i * n + p] = c * vip + s * viq;
        V[i * n + q] = -s * vip + c * viq;
      }
    }

    float* eig_out = eig_all + static_cast<size_t>(b) * n;
    float* V_out = V_all + static_cast<size_t>(b) * nn;
    for (int i = 0; i < n; ++i) {
      eig_out[i] = B[i * n + i];
    }
    for (int k = 0; k < nn; ++k) {
      V_out[k] = V[k];
    }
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
    std::fprintf(stderr, "Unsupported --impl %s for cw13_dgeev (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = CW13_SMEM_BATCH;
    const int n = CW13_SMEM_N;
    const int nn = CW13_SMEM_NN;
    std::vector<float> h_A(static_cast<size_t>(batch) * nn, 0.0f);
    std::vector<float> h_eig(static_cast<size_t>(batch) * n, 0.0f);
    std::vector<float> h_V(static_cast<size_t>(batch) * nn, 0.0f);

    for (int b = 0; b < batch; ++b) {
      float* Ab = h_A.data() + static_cast<size_t>(b) * nn;
      float shift = 0.05f * static_cast<float>((b % 19) - 9);
      for (int i = 0; i < n; ++i) {
        Ab[i * n + i] = static_cast<float>(n + 1 + 2 * i) +
                        shift * static_cast<float>(i + 1);
        for (int j = i + 1; j < n; ++j) {
          int code = ((b * 7 + i * 13 + j * 17) % 15) - 7;
          float val = static_cast<float>(code) * 0.2f;
          Ab[i * n + j] = val;
          Ab[j * n + i] = val;
        }
      }
    }

    float *d_A = nullptr, *d_eig = nullptr, *d_V = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t A_bytes = h_A.size() * sizeof(float);
    const size_t eig_bytes = h_eig.size() * sizeof(float);
    const size_t V_bytes = h_V.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_A, A_bytes));
    CUDA_CHECK(cudaMalloc(&d_eig, eig_bytes));
    CUDA_CHECK(cudaMalloc(&d_V, V_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), A_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw13_dgeev_smem_kernel<<<1, CW13_SMEM_THREADS>>>(
          d_A, d_eig, d_V, CW13_SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) {
      launch_smem();
    }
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
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
      cyc_samples.push_back(static_cast<double>(h_cyc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    size_t mid = us_samples.size() / 2;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = (us_samples.size() % 2 == 1)
                           ? us_samples[mid]
                           : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_eig.data(), d_eig, eig_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_V.data(), d_V, V_bytes, cudaMemcpyDeviceToHost));
    });

    double smem_hw_cycles =
        (cyc_samples.size() % 2 == 1)
            ? cyc_samples[mid]
            : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      constexpr double tol = 1e-4;
      std::vector<float> ref_eig(n, 0.0f);
      std::vector<float> ref_V(nn, 0.0f);
      std::vector<float> gpu_sorted(n, 0.0f);
      std::vector<float> ref_sorted(n, 0.0f);
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      for (int b = 0; b < batch; ++b) {
        const float* Ab = h_A.data() + static_cast<size_t>(b) * nn;
        const float* eig_b = h_eig.data() + static_cast<size_t>(b) * n;
        const float* Vb = h_V.data() + static_cast<size_t>(b) * nn;
        dgeev(n, Ab, ref_eig.data(), ref_V.data());
        for (int i = 0; i < n; ++i) {
          gpu_sorted[i] = eig_b[i];
          ref_sorted[i] = ref_eig[i];
        }
        std::sort(gpu_sorted.begin(), gpu_sorted.end());
        std::sort(ref_sorted.begin(), ref_sorted.end());
        bool mat_fail = false;
        for (int i = 0; i < n; ++i) {
          double abs_err = std::fabs(static_cast<double>(gpu_sorted[i]) -
                                     static_cast<double>(ref_sorted[i]));
          double denom = std::max(1.0, std::fabs(static_cast<double>(ref_sorted[i])));
          double rel_err = abs_err / denom;
          if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
          if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
          if (abs_err > tol) mat_fail = true;
        }
        for (int k = 0; k < n; ++k) {
          for (int i = 0; i < n; ++i) {
            double lhs = 0.0;
            for (int j = 0; j < n; ++j) {
              lhs += static_cast<double>(Ab[i * n + j]) *
                     static_cast<double>(Vb[j * n + k]);
            }
            double rhs = static_cast<double>(eig_b[k]) *
                         static_cast<double>(Vb[i * n + k]);
            double err = std::fabs(lhs - rhs);
            if (err > vs.max_abs_err) vs.max_abs_err = err;
            if (err > tol) mat_fail = true;
          }
          for (int j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int i = 0; i < n; ++i) {
              dot += static_cast<double>(Vb[i * n + k]) *
                     static_cast<double>(Vb[i * n + j]);
            }
            double err = std::fabs(dot - ((k == j) ? 1.0 : 0.0));
            if (err > vs.max_abs_err) vs.max_abs_err = err;
            if (err > tol) mat_fail = true;
          }
        }
        if (mat_fail) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_eig));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_cyc));

    const uint64_t denom_count =
        static_cast<uint64_t>(CW13_SMEM_REPS) * static_cast<uint64_t>(batch);

    BenchRecord rec;
    rec.case_id = "cw13_dgeev";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" +
                     std::to_string(n) + ",reps=" +
                     std::to_string(CW13_SMEM_REPS);
    rec.denom_type = "matrix";
    rec.denom_count = denom_count;
    rec.flops = static_cast<double>(denom_count) * (20.0 * n * n * n);
    rec.bytes_moved = static_cast<double>(CW13_SMEM_REPS) *
                      static_cast<double>(A_bytes + eig_bytes + V_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW13_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = smem_hw_cycles;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 16 reps, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int n = 3;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 3;
  } else if (cli.tier == "sm1") {
    batch = 2048;
    n = 3;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    n = 3;
  } else if (cli.tier == "custom") {
    batch = 4096;
    n = 3;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  if (n > CW13_MAX_N) {
    std::fprintf(stderr, "cw13_dgeev supports n <= %d (got %d)\n", CW13_MAX_N, n);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int nn = n * n;
  std::vector<float> h_A(static_cast<size_t>(batch) * nn, 0.0f);
  std::vector<float> h_eig(static_cast<size_t>(batch) * n, 0.0f);
  std::vector<float> h_V(static_cast<size_t>(batch) * nn, 0.0f);

  for (int b = 0; b < batch; ++b) {
    float* Ab = h_A.data() + static_cast<size_t>(b) * nn;
    float shift = 0.05f * static_cast<float>((b % 19) - 9);
    for (int i = 0; i < n; ++i) {
      Ab[i * n + i] = static_cast<float>(n + 1 + 2 * i) + shift * static_cast<float>(i + 1);
      for (int j = i + 1; j < n; ++j) {
        int code = ((b * 7 + i * 13 + j * 17) % 15) - 7;
        float val = static_cast<float>(code) * 0.2f;
        Ab[i * n + j] = val;
        Ab[j * n + i] = val;
      }
    }
  }

  float *d_A = nullptr, *d_eig = nullptr, *d_V = nullptr;
  const size_t A_bytes = h_A.size() * sizeof(float);
  const size_t eig_bytes = h_eig.size() * sizeof(float);
  const size_t V_bytes = h_V.size() * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_A, A_bytes));
  CUDA_CHECK(cudaMalloc(&d_eig, eig_bytes));
  CUDA_CHECK(cudaMalloc(&d_V, V_bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), A_bytes, cudaMemcpyHostToDevice)); });

  const int threads = (batch < 256) ? (((batch + 31) / 32) * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw13_dgeev_kernel<<<blocks, threads>>>(batch, n, d_A, d_eig, d_V, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_eig.data(), d_eig, eig_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_V.data(), d_V, V_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    constexpr double tol = 1e-4;
    const int check_batch = std::min(batch, 64);
    std::vector<float> ref_eig(n, 0.0f);
    std::vector<float> ref_V(nn, 0.0f);
    std::vector<float> gpu_sorted(n, 0.0f);
    std::vector<float> ref_sorted(n, 0.0f);

    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    for (int b = 0; b < check_batch; ++b) {
      const float* Ab = h_A.data() + static_cast<size_t>(b) * nn;
      const float* eig_b = h_eig.data() + static_cast<size_t>(b) * n;
      const float* Vb = h_V.data() + static_cast<size_t>(b) * nn;

      dgeev(n, Ab, ref_eig.data(), ref_V.data());
      for (int i = 0; i < n; ++i) {
        gpu_sorted[i] = eig_b[i];
        ref_sorted[i] = ref_eig[i];
      }
      std::sort(gpu_sorted.begin(), gpu_sorted.end());
      std::sort(ref_sorted.begin(), ref_sorted.end());

      bool mat_fail = false;
      for (int i = 0; i < n; ++i) {
        double abs_err = std::fabs(static_cast<double>(gpu_sorted[i]) -
                                   static_cast<double>(ref_sorted[i]));
        double denom = std::max(1.0, std::fabs(static_cast<double>(ref_sorted[i])));
        double rel_err = abs_err / denom;
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
        if (abs_err > tol) mat_fail = true;
      }

      // Check eigen-residual A * V[:,k] == eig[k] * V[:,k] and V^T * V == I.
      for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
          double lhs = 0.0;
          for (int j = 0; j < n; ++j) {
            lhs += static_cast<double>(Ab[i * n + j]) *
                   static_cast<double>(Vb[j * n + k]);
          }
          double rhs = static_cast<double>(eig_b[k]) *
                       static_cast<double>(Vb[i * n + k]);
          double err = std::fabs(lhs - rhs);
          if (err > vs.max_abs_err) vs.max_abs_err = err;
          if (err > tol) mat_fail = true;
        }
        for (int j = 0; j < n; ++j) {
          double dot = 0.0;
          for (int i = 0; i < n; ++i) {
            dot += static_cast<double>(Vb[i * n + k]) *
                   static_cast<double>(Vb[i * n + j]);
          }
          double err = std::fabs(dot - ((k == j) ? 1.0 : 0.0));
          if (err > vs.max_abs_err) vs.max_abs_err = err;
          if (err > tol) mat_fail = true;
        }
      }
      if (mat_fail) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_eig));
  CUDA_CHECK(cudaFree(d_V));

  BenchRecord rec;
  rec.case_id = "cw13_dgeev";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "Batch=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "matrix";
  rec.denom_count = static_cast<uint64_t>(batch);
  rec.flops = static_cast<double>(batch) * (20.0 * n * n * n);
  rec.bytes_moved = static_cast<double>(A_bytes + eig_bytes + V_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Batched symmetric Jacobi eigensolver FP32; 1 thread per matrix";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
