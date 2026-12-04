// ============================================================================
// File: app/gpu/aihot_fp32/ah18_safety_softmax.cu
// Description:
//     CUDA benchmark for AH18 Safe Softmax (FP32, 3-pass max/exp-sum/div).
//     Links directly against app/aihot_fp32/ah18_safety_softmax/ah18_safety_softmax.c
//     (-DAIHOT_NO_MAIN) as CPU golden reference.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void safety_softmax_fp32(const float* in, float* out, int rows, int cols);
}

namespace {

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__global__ void safety_softmax_fp32_kernel(const float* __restrict__ in,
                                           float* __restrict__ out, int rows,
                                           int cols, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  __shared__ float warp_buf[32];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;

  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    const float* row = in + static_cast<size_t>(r) * cols;
    float* orow = out + static_cast<size_t>(r) * cols;

    // Pass 1: row max
    float local_max = -FLT_MAX;
    for (int c = tid; c < cols; c += blockDim.x) {
      local_max = fmaxf(local_max, row[c]);
    }
    float wmax = warp_reduce_max(local_max);
    if (lane == 0) warp_buf[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
      float bmax = (lane < num_warps) ? warp_buf[lane] : -FLT_MAX;
      bmax = warp_reduce_max(bmax);
      if (lane == 0) s_max = bmax;
    }
    __syncthreads();

    // Pass 2: exp(x - max) and sum
    const float tmax = s_max;
    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
      float e = expf(row[c] - tmax);
      orow[c] = e;
      local_sum += e;
    }
    float wsum = warp_reduce_sum(local_sum);
    if (lane == 0) warp_buf[warp_id] = wsum;
    __syncthreads();
    if (warp_id == 0) {
      float bsum = (lane < num_warps) ? warp_buf[lane] : 0.0f;
      bsum = warp_reduce_sum(bsum);
      if (lane == 0) s_inv_sum = 1.0f / bsum;
    }
    __syncthreads();

    // Pass 3: normalize
    const float inv_sum = s_inv_sum;
    for (int c = tid; c < cols; c += blockDim.x) {
      orow[c] *= inv_sum;
    }
    __syncthreads();
  }
}

constexpr int SMEM_ROWS = 16;
constexpr int SMEM_COLS = 256;
constexpr int SMEM_TOTAL = SMEM_ROWS * SMEM_COLS;  // 4096 floats = 16 KB
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void safety_softmax_fp32_smem_kernel(const float* __restrict__ in,
                                                float* __restrict__ out,
                                                int reps,
                                                uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ float s_in[SMEM_TOTAL];
  alignas(16) __shared__ float s_out[SMEM_TOTAL];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int num_warps = blockDim.x >> 5;

  for (int i = tid; i < SMEM_TOTAL; i += blockDim.x) {
    s_in[i] = in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const float4* __restrict__ s_in4 = reinterpret_cast<const float4*>(s_in);
  float4* __restrict__ s_out4 = reinterpret_cast<float4*>(s_out);
  constexpr int COLS4 = SMEM_COLS >> 2;  // 64 float4 per row = 2 per lane

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const float eps = static_cast<float>(reps - 1 - rep) * 1e-4f;
    for (int r = warp_id; r < SMEM_ROWS; r += num_warps) {
      const int row_base = r * COLS4;
      float4 v0 = s_in4[row_base + lane];
      float4 v1 = s_in4[row_base + lane + 32];
      v0.x += eps; v0.y += eps; v0.z += eps; v0.w += eps;
      v1.x += eps; v1.y += eps; v1.z += eps; v1.w += eps;

      float lmax = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                         fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
      float rmax = __shfl_sync(0xffffffffu, warp_reduce_max(lmax), 0);

      float4 e0 = {__expf(v0.x - rmax), __expf(v0.y - rmax),
                   __expf(v0.z - rmax), __expf(v0.w - rmax)};
      float4 e1 = {__expf(v1.x - rmax), __expf(v1.y - rmax),
                   __expf(v1.z - rmax), __expf(v1.w - rmax)};
      float lsum = (e0.x + e0.y) + (e0.z + e0.w) + (e1.x + e1.y) + (e1.z + e1.w);
      float inv_sum = __shfl_sync(0xffffffffu, __frcp_rn(warp_reduce_sum(lsum)), 0);

      float4 o0 = {e0.x * inv_sum, e0.y * inv_sum, e0.z * inv_sum, e0.w * inv_sum};
      float4 o1 = {e1.x * inv_sum, e1.y * inv_sum, e1.z * inv_sum, e1.w * inv_sum};
      s_out4[row_base + lane] = o0;
      s_out4[row_base + lane + 32] = o1;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_TOTAL; i += blockDim.x) {
    out[i] = s_out[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int rows_ov = -1, cols_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_ov = std::atoi(argv[++i]);
    } else if (arg == "--cols" && i + 1 < argc) {
      cols_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah18_safety_softmax\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t total = SMEM_TOTAL;
    const size_t bytes = total * sizeof(float);
    std::vector<float> h_in(total), h_out(total, 0.0f);
    for (size_t i = 0; i < total; ++i) {
      h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    }

    float *d_in = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    });

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch = [&]() {
      safety_softmax_fp32_smem_kernel<<<1, smem_threads>>>(d_in, d_out, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      const double tol_abs = 1e-5;
      const double tol_rel = 1e-5;
      std::vector<float> h_ref(total, 0.0f);
      safety_softmax_fp32(h_in.data(), h_ref.data(), SMEM_ROWS, SMEM_COLS);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        double diff = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        double denom = std::fabs(static_cast<double>(h_ref[i]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah18_safety_softmax";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "fp32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "rows=" + std::to_string(SMEM_ROWS) + ",cols=" +
                     std::to_string(SMEM_COLS) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "input";
    rec.denom_count = static_cast<uint64_t>(total) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 5.0 * static_cast<double>(total) * static_cast<double>(SMEM_REPS);
    rec.bytes_moved = 2.0 * static_cast<double>(bytes) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 3-pass FP32 safe softmax (clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int rows = 4, cols = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    rows = 4;
    cols = 16;
  } else if (cli.tier == "sm1") {
    rows = 512;
    cols = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    rows = 4096;
    cols = 4096;
  } else if (cli.tier == "custom") {
    rows = 1024;
    cols = 1024;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (rows_ov > 0) rows = rows_ov;
  if (cols_ov > 0) cols = cols_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const size_t total = static_cast<size_t>(rows) * cols;
  const size_t bytes = total * sizeof(float);
  std::vector<float> h_in(total), h_out(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    h_in[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  });

  int threads = (cols <= 32) ? 32 : ((cols <= 128) ? 128 : 256);
  int blocks = rows;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    safety_softmax_fp32_kernel<<<blocks, threads>>>(d_in, d_out, rows, cols,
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    const double tol_abs = 1e-5;
    const double tol_rel = 1e-5;
    const int sample_rows = (rows <= 128) ? rows : 64;
    std::vector<float> ref_row(cols, 0.0f);
    vs.mode = (sample_rows == rows) ? "full" : "sampled_rows";
    vs.checked_elements = static_cast<size_t>(sample_rows) * cols;
    for (int s = 0; s < sample_rows; ++s) {
      int r = (sample_rows == 1) ? 0 : (s * (rows - 1)) / (sample_rows - 1);
      safety_softmax_fp32(h_in.data() + static_cast<size_t>(r) * cols,
                          ref_row.data(), 1, cols);
      const float* got = h_out.data() + static_cast<size_t>(r) * cols;
      for (int c = 0; c < cols; ++c) {
        double diff = std::fabs(static_cast<double>(got[c]) - static_cast<double>(ref_row[c]));
        double denom = std::fabs(static_cast<double>(ref_row[c]));
        double rel = (denom > 1e-12) ? (diff / denom) : diff;
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        if (rel > vs.max_rel_err) vs.max_rel_err = rel;
        if (!(diff <= tol_abs || rel <= tol_rel)) ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah18_safety_softmax";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "rows=" + std::to_string(rows) + ",cols=" + std::to_string(cols);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 5.0 * static_cast<double>(total);
  rec.bytes_moved = 2.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "3-pass warp-shuffle FP32 safe softmax (CUDA Core + SFU expf)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
