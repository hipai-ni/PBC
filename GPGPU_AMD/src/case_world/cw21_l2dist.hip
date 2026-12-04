// ============================================================================
// File: cw21_l2dist.cu
// Description:
//     CUDA/HIP-compatible benchmark for case_world 21_L2Distance (FP32):
//         out[b] = sqrtf(sum_{i=0}^{dim-1} (a[b*dim+i] - b[b*dim+i])^2)
//     Links directly against app/case_world/21_L2Distance/cw21_L2Distance.c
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
float L2Distance(const float* a, const float* b, int n);
}

__global__ void cw21_l2dist_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ out, int batch, int dim,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  extern __shared__ float sdata[];

  int tid = threadIdx.x;
  for (int b_idx = blockIdx.x; b_idx < batch; b_idx += gridDim.x) {
    const float* a_row = A + static_cast<size_t>(b_idx) * dim;
    const float* b_row = B + static_cast<size_t>(b_idx) * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
      float d = a_row[i] - b_row[i];
      sum += d * d;
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        sdata[tid] += sdata[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      out[b_idx] = (dim > 0) ? sqrtf(sdata[0]) : 0.0f;
    }
    __syncthreads();
  }
}

static constexpr int SMEM_BATCH = 128;
static constexpr int SMEM_DIM = 32;
static constexpr int SMEM_THREADS = 128;
static constexpr int SMEM_REPS = 128;

__global__ void cw21_l2dist_smem_kernel(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ out, int reps,
                                        uint64_t* __restrict__ d_cyc) {
  __shared__ float s_A[SMEM_DIM][SMEM_BATCH];
  __shared__ float s_B[SMEM_DIM][SMEM_BATCH];
  __shared__ float s_out[SMEM_BATCH];

  const int tid = threadIdx.x;
  for (int i = 0; i < SMEM_DIM; ++i) {
    s_A[i][tid] = A[tid * SMEM_DIM + i];
    s_B[i][tid] = B[tid * SMEM_DIM + i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    const float eps = static_cast<float>(reps - 1 - r) * 1e-4f;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < SMEM_DIM; ++i) {
      float d = (s_A[i][tid] - s_B[i][tid]) + eps;
      sum = fmaf(d, d, sum);
    }
    s_out[tid] = sqrtf(sum);
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  out[tid] = s_out[tid];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int dim_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--dim" && i + 1 < argc) {
      dim_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw21_l2dist (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int batch = SMEM_BATCH, dim = SMEM_DIM;
    const size_t total_pairs = static_cast<size_t>(batch) * dim;
    std::vector<float> h_A(total_pairs), h_B(total_pairs), h_out(batch, 0.0f);
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < dim; ++i) {
        size_t idx = static_cast<size_t>(b) * dim + i;
        h_A[idx] = static_cast<float>(((i + b * 3) % 33) - 16) * 0.25f;
        h_B[idx] = static_cast<float>(((i * 3 + b) % 11) - 5) * 0.5f;
      }
    }

    float *d_A = nullptr, *d_B = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = total_pairs * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(batch) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_A, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_B, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), in_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw21_l2dist_smem_kernel<<<1, SMEM_THREADS>>>(d_A, d_B, d_out, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(batch);
    if (cli.verify) {
      vs.mode = "full";
      vs.checked_elements = static_cast<size_t>(batch);
      for (int b = 0; b < batch; ++b) {
        float ref = L2Distance(h_A.data() + static_cast<size_t>(b) * dim,
                               h_B.data() + static_cast<size_t>(b) * dim, dim);
        double abs_err = std::fabs(static_cast<double>(h_out[b]) - static_cast<double>(ref));
        if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
        if (abs_err > 1e-4) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t denom_count = static_cast<uint64_t>(total_pairs) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw21_l2dist";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",D=" + std::to_string(dim) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "pair";
    rec.denom_count = denom_count;
    rec.flops = (3.0 * static_cast<double>(total_pairs) + batch) * SMEM_REPS;
    rec.bytes_moved = (2.0 * static_cast<double>(in_bytes) + out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident FP32 L2 distance (transposed 32.5 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int dim = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    dim = 32;
  } else if (cli.tier == "sm1") {
    batch = 1024;
    dim = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 65536;
    dim = 256;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    dim = (dim_override > 0) ? dim_override : 256;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (dim_override > 0) dim = dim_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total_pairs = static_cast<size_t>(batch) * static_cast<size_t>(dim);
  std::vector<float> h_A(total_pairs), h_B(total_pairs), h_out(batch, 0.0f);
  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i < dim; ++i) {
      size_t idx = static_cast<size_t>(b) * dim + i;
      h_A[idx] = static_cast<float>(((i + b * 3) % 33) - 16) * 0.25f;
      h_B[idx] = static_cast<float>(((i * 3 + b) % 11) - 5) * 0.5f;
    }
  }

  float *d_A = nullptr, *d_B = nullptr, *d_out = nullptr;
  const size_t in_bytes = total_pairs * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(batch) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_A, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_B, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), in_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), in_bytes, cudaMemcpyHostToDevice));
  });

  int threads = 256;
  if (dim <= 32) {
    threads = 32;
  } else if (dim <= 64) {
    threads = 64;
  } else if (dim <= 128) {
    threads = 128;
  }
  int blocks = batch;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;
  const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(float);

  auto launch = [&](uint32_t* sm_hits) {
    cw21_l2dist_kernel<<<blocks, threads, smem_bytes>>>(d_A, d_B, d_out, batch,
                                                        dim, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(batch);
  if (cli.verify) {
    const int check_batch = (batch < 64) ? batch : 64;
    vs.mode = (check_batch == batch) ? "full" : "sampled";
    vs.checked_elements = static_cast<size_t>(check_batch);
    vs.mismatch_count = 0;
    for (int b = 0; b < check_batch; ++b) {
      float ref = L2Distance(h_A.data() + static_cast<size_t>(b) * dim,
                             h_B.data() + static_cast<size_t>(b) * dim, dim);
      double abs_err = std::fabs(static_cast<double>(h_out[b]) -
                                 static_cast<double>(ref));
      double rel_err = abs_err / (std::fabs(static_cast<double>(ref)) + 1e-12);
      if (abs_err > vs.max_abs_err) vs.max_abs_err = abs_err;
      if (rel_err > vs.max_rel_err) vs.max_rel_err = rel_err;
      if (abs_err > 1e-4) {
        ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "cw21_l2dist";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",D=" + std::to_string(dim);
  rec.denom_type = "pair";
  rec.denom_count = static_cast<uint64_t>(total_pairs);
  rec.flops = 3.0 * static_cast<double>(total_pairs) + static_cast<double>(batch);
  rec.bytes_moved = 2.0 * static_cast<double>(in_bytes) + static_cast<double>(out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "block-per-vector shared-mem reduction; FP32 L2 distance";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
