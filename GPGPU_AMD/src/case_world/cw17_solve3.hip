// ============================================================================
// File: backends/gpu_nv/case_world/cw17_solve3.cu
// Description:
//     CUDA/HIP benchmark for Case World 17 solve3:
//         Batched 3x3 linear system solver A*x = b via Gauss-Jordan elimination
//         with partial pivoting in FP32.
//     Links directly against app/case_world/17_solve3/cw17_solve3.c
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
int solve3(const float A[3][3], const float b[3], float x[3]);
}

__global__ void cw17_solve3_kernel(const float* __restrict__ A_all,
                                   const float* __restrict__ b_all,
                                   float* __restrict__ x_all,
                                   int32_t* __restrict__ status_all, int batch,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int sys = idx; sys < batch; sys += stride) {
    const float* A = A_all + static_cast<size_t>(sys) * 9;
    const float* bv = b_all + static_cast<size_t>(sys) * 3;
    float* xv = x_all + static_cast<size_t>(sys) * 3;

    float M[3][4];
    for (int i = 0; i < 3; ++i) {
      M[i][0] = A[i * 3 + 0];
      M[i][1] = A[i * 3 + 1];
      M[i][2] = A[i * 3 + 2];
      M[i][3] = bv[i];
    }

    int status = 0;
    for (int k = 0; k < 3; ++k) {
      int piv = k;
      for (int i = k + 1; i < 3; ++i) {
        if (fabsf(M[i][k]) > fabsf(M[piv][k])) {
          piv = i;
        }
      }
      if (fabsf(M[piv][k]) < 1e-8f) {
        status = -1;
        break;
      }
      if (piv != k) {
        for (int j = k; j < 4; ++j) {
          float t = M[k][j];
          M[k][j] = M[piv][j];
          M[piv][j] = t;
        }
      }
      float diag = M[k][k];
      for (int j = k; j < 4; ++j) {
        M[k][j] /= diag;
      }
      for (int i = 0; i < 3; ++i) {
        if (i == k) continue;
        float f = M[i][k];
        for (int j = k; j < 4; ++j) {
          M[i][j] -= f * M[k][j];
        }
      }
    }

    status_all[sys] = status;
    if (status == 0) {
      xv[0] = M[0][3];
      xv[1] = M[1][3];
      xv[2] = M[2][3];
    } else {
      xv[0] = 0.0f;
      xv[1] = 0.0f;
      xv[2] = 0.0f;
    }
  }
}

static constexpr int SMEM_BATCH = 512;
static constexpr int SMEM_THREADS = 512;
static constexpr int SMEM_REPS = 64;

__global__ void cw17_solve3_smem_kernel(const float* __restrict__ A_all,
                                        const float* __restrict__ b_all,
                                        float* __restrict__ x_all,
                                        int32_t* __restrict__ status_all,
                                        int reps,
                                        uint64_t* __restrict__ d_cyc) {
  __shared__ float s_A[9][SMEM_BATCH];
  __shared__ float s_b[3][SMEM_BATCH];
  __shared__ float s_x[3][SMEM_BATCH];
  __shared__ int32_t s_status[SMEM_BATCH];

  const int tid = threadIdx.x;
  for (int sys = tid; sys < SMEM_BATCH; sys += SMEM_THREADS) {
    for (int k = 0; k < 9; ++k) s_A[k][sys] = A_all[sys * 9 + k];
    for (int k = 0; k < 3; ++k) s_b[k][sys] = b_all[sys * 3 + k];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float eps = static_cast<float>(reps - 1 - r) * 1e-4f;
    float M[3][4];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      M[i][0] = s_A[i * 3 + 0][tid];
      M[i][1] = s_A[i * 3 + 1][tid];
      M[i][2] = s_A[i * 3 + 2][tid];
      M[i][3] = s_b[i][tid] + (i == 0 ? eps : 0.0f);
    }
    int status = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int piv = k;
#pragma unroll
      for (int i = k + 1; i < 3; ++i) {
        if (fabsf(M[i][k]) > fabsf(M[piv][k])) piv = i;
      }
      if (fabsf(M[piv][k]) < 1e-8f) { status = -1; break; }
      if (piv != k) {
#pragma unroll
        for (int j = k; j < 4; ++j) {
          float t = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = t;
        }
      }
      float inv_d = __frcp_rn(M[k][k]);
#pragma unroll
      for (int j = k; j < 4; ++j) M[k][j] *= inv_d;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        if (i != k) {
          float f = M[i][k];
#pragma unroll
          for (int j = k; j < 4; ++j) M[i][j] = fmaf(-f, M[k][j], M[i][j]);
        }
      }
    }
    s_status[tid] = status;
    s_x[0][tid] = (status == 0) ? M[0][3] : 0.0f;
    s_x[1][tid] = (status == 0) ? M[1][3] : 0.0f;
    s_x[2][tid] = (status == 0) ? M[2][3] : 0.0f;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int sys = tid; sys < SMEM_BATCH; sys += SMEM_THREADS) {
    status_all[sys] = s_status[sys];
    for (int k = 0; k < 3; ++k) x_all[sys * 3 + k] = s_x[k][sys];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw17_solve3 (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = SMEM_BATCH;
    std::vector<float> h_A(static_cast<size_t>(batch) * 9, 0.0f);
    std::vector<float> h_b(static_cast<size_t>(batch) * 3, 0.0f);
    std::vector<float> h_x(static_cast<size_t>(batch) * 3, 0.0f);
    std::vector<int32_t> h_status(batch, 0);
    for (int sys = 0; sys < batch; ++sys) {
      float* A = h_A.data() + static_cast<size_t>(sys) * 9;
      float* bv = h_b.data() + static_cast<size_t>(sys) * 3;
      if (sys == 15) {
        const float sing[9] = {1.0f, 2.0f, 3.0f, 2.0f, 4.0f, 6.0f, 0.0f, 1.0f, 1.0f};
        for (int k = 0; k < 9; ++k) A[k] = sing[k];
        bv[0] = 1.0f; bv[1] = 2.0f; bv[2] = 3.0f;
        continue;
      }
      if (sys == 0) {
        const float piv_mat[9] = {0.0f, 2.0f, -1.0f, 3.0f, -1.0f, 2.0f, 1.0f, 4.0f, 1.0f};
        for (int k = 0; k < 9; ++k) A[k] = piv_mat[k];
        bv[0] = -3.5f; bv[1] = 8.5f; bv[2] = -3.5f;
        continue;
      }
      A[0] = 4.0f + 0.1f * static_cast<float>(sys % 11);
      A[1] = 0.25f * static_cast<float>(((sys * 5) % 7) - 3);
      A[2] = 0.25f * static_cast<float>(((sys * 7) % 7) - 3);
      A[3] = 0.25f * static_cast<float>(((sys * 11) % 7) - 3);
      A[4] = 5.0f + 0.1f * static_cast<float>((sys * 3) % 13);
      A[5] = 0.25f * static_cast<float>(((sys * 13) % 7) - 3);
      A[6] = 0.25f * static_cast<float>(((sys * 17) % 7) - 3);
      A[7] = 0.25f * static_cast<float>(((sys * 19) % 7) - 3);
      A[8] = 4.5f + 0.1f * static_cast<float>((sys * 7) % 9);
      bv[0] = -2.0f + 0.25f * static_cast<float>(sys % 17);
      bv[1] = 1.5f - 0.125f * static_cast<float>((sys * 3) % 19);
      bv[2] = -0.5f + 0.2f * static_cast<float>((sys * 5) % 15);
    }

    float *d_A = nullptr, *d_b = nullptr, *d_x = nullptr;
    int32_t* d_status = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t A_bytes = h_A.size() * sizeof(float);
    const size_t b_bytes = h_b.size() * sizeof(float);
    const size_t x_bytes = h_x.size() * sizeof(float);
    const size_t status_bytes = h_status.size() * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_A, A_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_status, status_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), A_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw17_solve3_smem_kernel<<<1, SMEM_THREADS>>>(d_A, d_b, d_x, d_status, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_x.data(), d_x, x_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, status_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      constexpr double tol = 1e-4;
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      for (int sys = 0; sys < batch; ++sys) {
        float A_loc[3][3];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) A_loc[i][j] = h_A[static_cast<size_t>(sys) * 9 + i * 3 + j];
        const float* bv = h_b.data() + static_cast<size_t>(sys) * 3;
        const float* xv = h_x.data() + static_cast<size_t>(sys) * 3;
        float ref_x[3] = {0.0f, 0.0f, 0.0f};
        int ref_status = solve3(A_loc, bv, ref_x);
        bool fail = (h_status[sys] != ref_status);
        if (!fail && ref_status == 0) {
          for (int i = 0; i < 3; ++i) {
            double abs_err = std::fabs(static_cast<double>(xv[i]) - static_cast<double>(ref_x[i]));
            if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
            if (abs_err > tol) fail = true;
          }
        }
        if (fail) ++vs.mismatch_count;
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

    uint64_t total_sys = static_cast<uint64_t>(batch) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw17_solve3";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "Batch=" + std::to_string(batch) + ",3x3,reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "system";
    rec.denom_count = total_sys;
    rec.flops = static_cast<double>(total_sys) * 60.0;
    rec.bytes_moved = static_cast<double>(A_bytes + b_bytes + x_bytes + status_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 3x3 Gauss-Jordan solver (transposed 32 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
  } else if (cli.tier == "sm1") {
    batch = 8192;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
  } else if (cli.tier == "custom") {
    batch = 16384;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<float> h_A(static_cast<size_t>(batch) * 9, 0.0f);
  std::vector<float> h_b(static_cast<size_t>(batch) * 3, 0.0f);
  std::vector<float> h_x(static_cast<size_t>(batch) * 3, 0.0f);
  std::vector<int32_t> h_status(batch, 0);

  for (int sys = 0; sys < batch; ++sys) {
    float* A = h_A.data() + static_cast<size_t>(sys) * 9;
    float* bv = h_b.data() + static_cast<size_t>(sys) * 3;
    if (sys == 15 && batch > 16) {
      // Singular system exercises status == -1 path.
      const float sing[9] = {1.0f, 2.0f, 3.0f, 2.0f, 4.0f, 6.0f, 0.0f, 1.0f, 1.0f};
      for (int k = 0; k < 9; ++k) A[k] = sing[k];
      bv[0] = 1.0f;
      bv[1] = 2.0f;
      bv[2] = 3.0f;
      continue;
    }
    if (sys == 0) {
      // Requires pivoting at k = 0 (A[0][0] == 0.0f).
      const float piv_mat[9] = {0.0f, 2.0f, -1.0f, 3.0f, -1.0f, 2.0f, 1.0f, 4.0f, 1.0f};
      for (int k = 0; k < 9; ++k) A[k] = piv_mat[k];
      bv[0] = -3.5f;
      bv[1] = 8.5f;
      bv[2] = -3.5f;
      continue;
    }
    float d0 = 4.0f + 0.1f * static_cast<float>(sys % 11);
    float d1 = 5.0f + 0.1f * static_cast<float>((sys * 3) % 13);
    float d2 = 4.5f + 0.1f * static_cast<float>((sys * 7) % 9);
    float o01 = 0.25f * static_cast<float>(((sys * 5) % 7) - 3);
    float o02 = 0.25f * static_cast<float>(((sys * 7) % 7) - 3);
    float o10 = 0.25f * static_cast<float>(((sys * 11) % 7) - 3);
    float o12 = 0.25f * static_cast<float>(((sys * 13) % 7) - 3);
    float o20 = 0.25f * static_cast<float>(((sys * 17) % 7) - 3);
    float o21 = 0.25f * static_cast<float>(((sys * 19) % 7) - 3);
    A[0] = d0;
    A[1] = o01;
    A[2] = o02;
    A[3] = o10;
    A[4] = d1;
    A[5] = o12;
    A[6] = o20;
    A[7] = o21;
    A[8] = d2;
    bv[0] = -2.0f + 0.25f * static_cast<float>(sys % 17);
    bv[1] = 1.5f - 0.125f * static_cast<float>((sys * 3) % 19);
    bv[2] = -0.5f + 0.2f * static_cast<float>((sys * 5) % 15);
  }

  float *d_A = nullptr, *d_b = nullptr, *d_x = nullptr;
  int32_t* d_status = nullptr;
  const size_t A_bytes = h_A.size() * sizeof(float);
  const size_t b_bytes = h_b.size() * sizeof(float);
  const size_t x_bytes = h_x.size() * sizeof(float);
  const size_t status_bytes = h_status.size() * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_A, A_bytes));
  CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
  CUDA_CHECK(cudaMalloc(&d_status, status_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), A_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? (((batch + 31) / 32) * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw17_solve3_kernel<<<blocks, threads>>>(d_A, d_b, d_x, d_status, batch,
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
    CUDA_CHECK(cudaMemcpy(h_x.data(), d_x, x_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, status_bytes,
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    constexpr double tol = 1e-4;
    const int check_batch = std::min(batch, 64);
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    for (int sys = 0; sys < check_batch; ++sys) {
      float A_loc[3][3];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          A_loc[i][j] = h_A[static_cast<size_t>(sys) * 9 + i * 3 + j];
        }
      }
      const float* bv = h_b.data() + static_cast<size_t>(sys) * 3;
      const float* xv = h_x.data() + static_cast<size_t>(sys) * 3;
      float ref_x[3] = {0.0f, 0.0f, 0.0f};
      int ref_status = solve3(A_loc, bv, ref_x);
      bool fail = (h_status[sys] != ref_status);
      if (!fail && ref_status == 0) {
        for (int i = 0; i < 3; ++i) {
          double abs_err = std::fabs(static_cast<double>(xv[i]) -
                                     static_cast<double>(ref_x[i]));
          double denom = std::max(1.0, std::fabs(static_cast<double>(ref_x[i])));
          double rel_err = abs_err / denom;
          if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
          if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
          if (abs_err > tol) fail = true;
        }
      }
      if (fail) ++vs.mismatch_count;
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
  rec.case_id = "cw17_solve3";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "Batch=" + std::to_string(batch) + ",3x3";
  rec.denom_type = "system";
  rec.denom_count = static_cast<uint64_t>(batch);
  rec.flops = static_cast<double>(batch) * 60.0;
  rec.bytes_moved = static_cast<double>(A_bytes + b_bytes + x_bytes + status_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Batched 3x3 Gauss-Jordan solver with partial pivoting FP32";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
