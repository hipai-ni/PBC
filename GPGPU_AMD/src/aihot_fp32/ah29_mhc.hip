// ============================================================================
// File: app/gpu/aihot_fp32/ah29_mhc.cu
// Description:
//     CUDA benchmark for AH29 Manifold-Constrained Hyper-Connections (INT32
//     contract matching app/aihot_fp32/ah29_mhc/ah29_mhc.c):
//       20-iter 2x2 integer Sinkhorn + stream mix + piecewise tanh + residual.
//     Links directly against ah29_mhc.c (-Dmain=aihot_orig_main).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void mhc_i(const int32_t* x, int32_t* y, const int32_t* logits, int d);
}

namespace {

__device__ __forceinline__ int32_t w_shift_dev(int32_t gap) {
  if (gap <= 0) return static_cast<int32_t>(1u << 16);
  if (gap >= 16) return 0;
  return static_cast<int32_t>((1u << 16) >> gap);
}

__device__ __forceinline__ int32_t qnorm_dev(int32_t h, int32_t rs) {
  if (rs <= 0) return 0;
  uint64_t num = static_cast<uint64_t>(static_cast<uint32_t>(h)) << 16;
  uint64_t den = static_cast<uint64_t>(static_cast<uint32_t>(rs));
  return static_cast<int32_t>(num / den);
}

__device__ __forceinline__ int32_t tanh_i_dev(int32_t x) {
  uint32_t ax = (x < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(x))
                        : static_cast<uint32_t>(x);
  uint32_t y = (ax >> 3) ? 7u : ax;
  return (x < 0) ? -static_cast<int32_t>(y) : static_cast<int32_t>(y);
}

// One block per batch token: thread 0 computes 2x2 Sinkhorn H[4], then all
// threads stream-mix across d.
__global__ void mhc_i_kernel(const int32_t* __restrict__ x,
                             int32_t* __restrict__ y,
                             const int32_t* __restrict__ logits, int batches,
                             int d, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ int32_t s_h[4];

  for (int b = blockIdx.x; b < batches; b += gridDim.x) {
    if (threadIdx.x == 0) {
      const int32_t* lb = logits + static_cast<size_t>(b) * 4;
      int32_t mx = lb[0];
      for (int j = 1; j < 4; ++j) {
        if (lb[j] > mx) mx = lb[j];
      }
      int32_t h0 = w_shift_dev(mx - lb[0]);
      int32_t h1 = w_shift_dev(mx - lb[1]);
      int32_t h2 = w_shift_dev(mx - lb[2]);
      int32_t h3 = w_shift_dev(mx - lb[3]);
      for (int it = 0; it < 20; ++it) {
        int32_t rs0 = h0 + h1;
        int32_t rs1 = h2 + h3;
        h0 = qnorm_dev(h0, rs0);
        h1 = qnorm_dev(h1, rs0);
        h2 = qnorm_dev(h2, rs1);
        h3 = qnorm_dev(h3, rs1);
        int32_t cs0 = h0 + h2;
        int32_t cs1 = h1 + h3;
        h0 = qnorm_dev(h0, cs0);
        h2 = qnorm_dev(h2, cs0);
        h1 = qnorm_dev(h1, cs1);
        h3 = qnorm_dev(h3, cs1);
      }
      s_h[0] = h0;
      s_h[1] = h1;
      s_h[2] = h2;
      s_h[3] = h3;
    }
    __syncthreads();

    const int32_t h0 = s_h[0], h1 = s_h[1], h2 = s_h[2], h3 = s_h[3];
    const int32_t* xb = x + static_cast<size_t>(b) * 2 * d;
    int32_t* yb = y + static_cast<size_t>(b) * 2 * d;
    for (int di = threadIdx.x; di < d; di += blockDim.x) {
      int32_t x0 = xb[di];
      int32_t x1 = xb[d + di];
      int32_t mix0 = static_cast<int32_t>((static_cast<int64_t>(h0) * x0 +
                                           static_cast<int64_t>(h1) * x1) >>
                                          16);
      int32_t mix1 = static_cast<int32_t>((static_cast<int64_t>(h2) * x0 +
                                           static_cast<int64_t>(h3) * x1) >>
                                          16);
      int32_t f0 = tanh_i_dev(mix0);
      int32_t f1 = tanh_i_dev(mix1);
      int32_t o0 = static_cast<int32_t>((static_cast<int64_t>(h0) * f0 +
                                         static_cast<int64_t>(h2) * f0) >>
                                        16);
      int32_t o1 = static_cast<int32_t>((static_cast<int64_t>(h1) * f1 +
                                         static_cast<int64_t>(h3) * f1) >>
                                        16);
      yb[di] = mix0 + o0;
      yb[d + di] = mix1 + o1;
    }
    __syncthreads();
  }
}

constexpr int SMEM_B = 16;
constexpr int SMEM_D = 128;
constexpr int SMEM_TOTAL = SMEM_B * 2 * SMEM_D;  // 4096 int32 = 16 KB
constexpr int SMEM_THREADS = 256;
constexpr int SMEM_REPS = 64;

__global__ void mhc_i_smem_kernel(const int32_t* __restrict__ x,
                                  int32_t* __restrict__ y,
                                  const int32_t* __restrict__ logits, int reps,
                                  uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_x[SMEM_TOTAL];
  __shared__ int32_t s_y[SMEM_TOTAL];
  __shared__ int32_t s_logits[SMEM_B * 4];
  __shared__ int32_t s_h[SMEM_B * 4];

  const int tid = threadIdx.x;
  for (int i = tid; i < SMEM_TOTAL; i += SMEM_THREADS) s_x[i] = x[i];
  if (tid < SMEM_B * 4) s_logits[tid] = logits[tid];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const int32_t bias = reps - 1 - rep;
    if (tid < SMEM_B) {
      const int lb = tid * 4;
      int32_t l0 = s_logits[lb + 0];
      int32_t l1 = s_logits[lb + 1];
      int32_t l2 = s_logits[lb + 2];
      int32_t l3 = s_logits[lb + 3];
      int32_t mx = l0;
      if (l1 > mx) mx = l1;
      if (l2 > mx) mx = l2;
      if (l3 > mx) mx = l3;
      int32_t h0 = w_shift_dev(mx - l0);
      int32_t h1 = w_shift_dev(mx - l1);
      int32_t h2 = w_shift_dev(mx - l2);
      int32_t h3 = w_shift_dev(mx - l3);
#pragma unroll 1
      for (int it = 0; it < 20; ++it) {
        int32_t rs0 = h0 + h1;
        int32_t rs1 = h2 + h3;
        h0 = qnorm_dev(h0, rs0);
        h1 = qnorm_dev(h1, rs0);
        h2 = qnorm_dev(h2, rs1);
        h3 = qnorm_dev(h3, rs1);
        int32_t cs0 = h0 + h2;
        int32_t cs1 = h1 + h3;
        h0 = qnorm_dev(h0, cs0);
        h2 = qnorm_dev(h2, cs0);
        h1 = qnorm_dev(h1, cs1);
        h3 = qnorm_dev(h3, cs1);
      }
      s_h[lb + 0] = h0;
      s_h[lb + 1] = h1;
      s_h[lb + 2] = h2;
      s_h[lb + 3] = h3;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < SMEM_B * SMEM_D; idx += SMEM_THREADS) {
      const int b = idx >> 7;   // / 128
      const int di = idx & 127;
      const int32_t h0 = s_h[b * 4 + 0];
      const int32_t h1 = s_h[b * 4 + 1];
      const int32_t h2 = s_h[b * 4 + 2];
      const int32_t h3 = s_h[b * 4 + 3];
      const int base = b * (2 * SMEM_D);
      int32_t x0 = s_x[base + di] + bias;
      int32_t x1 = s_x[base + SMEM_D + di];
      int32_t mix0 = static_cast<int32_t>((static_cast<int64_t>(h0) * x0 +
                                           static_cast<int64_t>(h1) * x1) >> 16);
      int32_t mix1 = static_cast<int32_t>((static_cast<int64_t>(h2) * x0 +
                                           static_cast<int64_t>(h3) * x1) >> 16);
      int32_t f0 = tanh_i_dev(mix0);
      int32_t f1 = tanh_i_dev(mix1);
      int32_t o0 = static_cast<int32_t>((static_cast<int64_t>(h0) * f0 +
                                         static_cast<int64_t>(h2) * f0) >> 16);
      int32_t o1 = static_cast<int32_t>((static_cast<int64_t>(h1) * f1 +
                                         static_cast<int64_t>(h3) * f1) >> 16);
      s_y[base + di] = mix0 + o0;
      s_y[base + SMEM_D + di] = mix1 + o1;
    }
    __syncthreads();
    asm volatile("" ::: "memory");
  }

  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_TOTAL; i += SMEM_THREADS) y[i] = s_y[i];
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int b_ov = -1, d_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batches" && i + 1 < argc) {
      b_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah29_mhc\n", cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t total = SMEM_TOTAL;
    const size_t logits_elems = SMEM_B * 4;
    std::vector<int32_t> h_x(total), h_y(total, 0), h_logits(logits_elems);
    for (size_t i = 0; i < total; ++i) {
      h_x[i] = static_cast<int32_t>((i % 15) - 7);
    }
    for (size_t i = 0; i < logits_elems; ++i) {
      h_logits[i] = static_cast<int32_t>((i % 7) - 3);
    }

    int32_t *d_x = nullptr, *d_y = nullptr, *d_logits = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_logits, logits_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(),
                            logits_elems * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      mhc_i_smem_kernel<<<1, SMEM_THREADS>>>(d_x, d_y, d_logits, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      std::vector<int32_t> ref_y(static_cast<size_t>(2) * SMEM_D, 0);
      vs.mode = "full";
      vs.checked_elements = total;
      for (int b = 0; b < SMEM_B; ++b) {
        mhc_i(h_x.data() + static_cast<size_t>(b) * 2 * SMEM_D, ref_y.data(),
              h_logits.data() + static_cast<size_t>(b) * 4, SMEM_D);
        const int32_t* got = h_y.data() + static_cast<size_t>(b) * 2 * SMEM_D;
        for (int k = 0; k < 2 * SMEM_D; ++k) {
          if (got[k] != ref_y[k]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah29_mhc";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(SMEM_B) + ",D=" + std::to_string(SMEM_D) +
                     ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(total) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 0.0;
    rec.bytes_moved = (2.0 * static_cast<double>(total) +
                       static_cast<double>(logits_elems)) *
                      sizeof(int32_t) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident INT32 Sinkhorn(20) + 2-stream mix (clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batches = 1, d = 4;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batches = 1;
    d = 4;
  } else if (cli.tier == "sm1") {
    batches = 1024;
    d = 128;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batches = 32768;
    d = 256;
  } else if (cli.tier == "custom") {
    batches = 4096;
    d = 128;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (b_ov > 0) batches = b_ov;
  if (d_ov > 0) d = d_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(batches) * 2 * d;
  const size_t logits_elems = static_cast<size_t>(batches) * 4;
  std::vector<int32_t> h_x(total), h_y(total, 0), h_logits(logits_elems);

  if (cli.tier == "upu" && batches == 1 && d == 4) {
    h_x = {1, 1, 1, 1, 3, 3, 3, 3};
    h_logits = {1, -2, 3, -1};
  } else {
    for (size_t i = 0; i < total; ++i) {
      h_x[i] = static_cast<int32_t>((i % 15) - 7);
    }
    for (size_t i = 0; i < logits_elems; ++i) {
      h_logits[i] = static_cast<int32_t>((i % 7) - 3);
    }
  }

  int32_t *d_x = nullptr, *d_y = nullptr, *d_logits = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_logits, logits_elems * sizeof(int32_t)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(),
                          logits_elems * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  });

  int threads = (d <= 32) ? 32 : ((d <= 128) ? 128 : 256);
  int blocks = batches;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    mhc_i_kernel<<<blocks, threads>>>(d_x, d_y, d_logits, batches, d, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, total * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    const int check_b = (batches <= 256) ? batches : 64;
    std::vector<int32_t> ref_y(static_cast<size_t>(2) * d, 0);
    vs.mode = (check_b == batches) ? "full" : "sampled_batches";
    vs.checked_elements = static_cast<size_t>(check_b) * 2 * d;
    for (int s = 0; s < check_b; ++s) {
      int b = (check_b == 1) ? 0 : (s * (batches - 1)) / (check_b - 1);
      mhc_i(h_x.data() + static_cast<size_t>(b) * 2 * d, ref_y.data(),
            h_logits.data() + static_cast<size_t>(b) * 4, d);
      const int32_t* got = h_y.data() + static_cast<size_t>(b) * 2 * d;
      for (int k = 0; k < 2 * d; ++k) {
        if (got[k] != ref_y[k]) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_logits));

  BenchRecord rec;
  rec.case_id = "ah29_mhc";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batches) + ",D=" + std::to_string(d);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  rec.bytes_moved = (2.0 * static_cast<double>(total) +
                     static_cast<double>(logits_elems)) *
                    sizeof(int32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched INT32 Sinkhorn(20) + 2-stream mix matching ah29_mhc.c (INT32 CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
