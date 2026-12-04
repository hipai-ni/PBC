// ============================================================================
// File: backends/gpu_nv/case_world/cw20_maxpool2d.cu
// Description:
//     CUDA/HIP benchmark for Case World 20 MaxPool2D:
//         2D max pooling in signed int32 over complete ksize x ksize windows.
//     Links directly against app/case_world/20_MaxPool2D/cw20_MaxPool2D.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void MaxPool2D(const int32_t* x, int32_t h, int32_t w, int32_t ksize,
               int32_t stride, int32_t* y, int32_t* oh, int32_t* ow);
}

__global__ void cw20_maxpool2d_kernel(const int32_t* __restrict__ x, int32_t w,
                                      int32_t ksize, int32_t stride_val,
                                      int32_t out_h, int32_t out_w,
                                      int32_t* __restrict__ y,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int64_t total = static_cast<int64_t>(out_h) * static_cast<int64_t>(out_w);
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t grid_stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t p = idx; p < total; p += grid_stride) {
    int32_t r = static_cast<int32_t>(p / out_w);
    int32_t c = static_cast<int32_t>(p % out_w);
    int32_t i0 = r * stride_val;
    int32_t j0 = c * stride_val;
    int32_t mx = x[static_cast<int64_t>(i0) * w + j0];
    for (int32_t ki = 0; ki < ksize; ++ki) {
      int64_t row_off = static_cast<int64_t>(i0 + ki) * w + j0;
      for (int32_t kj = 0; kj < ksize; ++kj) {
        int32_t v = x[row_off + kj];
        if (v > mx) mx = v;
      }
    }
    y[p] = mx;
  }
}

static constexpr int SMEM_H = 64;
static constexpr int SMEM_W = 64;
static constexpr int SMEM_WP = SMEM_W + 1;
static constexpr int SMEM_OH = SMEM_H / 2;
static constexpr int SMEM_OW = SMEM_W / 2;
static constexpr int SMEM_IN = SMEM_H * SMEM_W;
static constexpr int SMEM_OUT = SMEM_OH * SMEM_OW;
static constexpr int SMEM_THREADS = 512;
static constexpr int SMEM_REPS = 128;

__global__ void cw20_maxpool2d_smem_kernel(const int32_t* __restrict__ x,
                                           int32_t* __restrict__ y, int reps,
                                           uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_x[SMEM_H * SMEM_WP];
  __shared__ int32_t s_y[SMEM_OUT];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int p = tid; p < SMEM_IN; p += bdim) {
    int r = p >> 6;
    int c = p & 63;
    s_x[r * SMEM_WP + c] = x[p];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    int32_t delta = reps - 1 - rep;
    for (int p = tid; p < SMEM_OUT; p += bdim) {
      int r = p >> 5;
      int c = p & 31;
      int row0 = (r << 1) * SMEM_WP + (c << 1);
      int row1 = row0 + SMEM_WP;
      int32_t m0 = max(max(s_x[row0], s_x[row0 + 1]),
                       max(s_x[row1], s_x[row1 + 1]));
      s_y[p] = m0 + delta;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int p = tid; p < SMEM_OUT; p += bdim) y[p] = s_y[p];
}

int main(int argc, char** argv) {
  CommonCli cli;
  int h_override = -1;
  int w_override = -1;
  int ksize_override = -1;
  int stride_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--h" && i + 1 < argc) {
      h_override = std::atoi(argv[++i]);
    } else if (arg == "--w" && i + 1 < argc) {
      w_override = std::atoi(argv[++i]);
    } else if (arg == "--ksize" && i + 1 < argc) {
      ksize_override = std::atoi(argv[++i]);
    } else if (arg == "--stride" && i + 1 < argc) {
      stride_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw20_maxpool2d (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t h = SMEM_H, w = SMEM_W, ksize = 2, stride_val = 2;
    const int32_t out_h = SMEM_OH, out_w = SMEM_OW;
    const size_t in_total = SMEM_IN, out_total = SMEM_OUT;
    std::vector<int32_t> h_x(in_total, 0), h_y(out_total, 0);
    for (size_t i = 0; i < in_total; ++i) {
      if ((i & 511) == 0) h_x[i] = INT32_MIN;
      else if ((i & 511) == 255) h_x[i] = INT32_MAX;
      else h_x[i] = static_cast<int32_t>(((static_cast<uint32_t>(i) * 2654435761u) >> 16) & 0xFFFFu) - 32768;
    }

    int32_t *d_x = nullptr, *d_y = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t in_bytes = in_total * sizeof(int32_t);
    const size_t out_bytes = out_total * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw20_maxpool2d_smem_kernel<<<1, SMEM_THREADS>>>(d_x, d_y, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, out_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = out_total;
    if (cli.verify) {
      std::vector<int32_t> h_ref(out_total, 0);
      int32_t ref_oh = -1, ref_ow = -1;
      MaxPool2D(h_x.data(), h, w, ksize, stride_val, h_ref.data(), &ref_oh, &ref_ow);
      vs.mode = "full";
      vs.checked_elements = out_total;
      vs.mismatch_count = (ref_oh == out_h && ref_ow == out_w) ? 0 : 1;
      for (size_t i = 0; i < out_total; ++i) {
        if (h_y[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_win = static_cast<uint64_t>(out_total) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw20_maxpool2d";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "H=" + std::to_string(h) + ",W=" + std::to_string(w) +
                     ",K=2,S=2,reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "window";
    rec.denom_count = total_win;
    rec.flops = static_cast<double>(total_win) * 3.0;
    rec.bytes_moved = static_cast<double>(in_bytes + out_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident 2D INT32 MaxPool2D (+1 pad, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t h = 32;
  int32_t w = 32;
  int32_t ksize = 2;
  int32_t stride_val = 2;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    h = 32;
    w = 32;
    ksize = 2;
    stride_val = 2;
  } else if (cli.tier == "sm1") {
    h = 1024;
    w = 1024;
    ksize = 2;
    stride_val = 2;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    h = 4096;
    w = 4096;
    ksize = 2;
    stride_val = 2;
  } else if (cli.tier == "custom") {
    h = 1024;
    w = 1024;
    ksize = 2;
    stride_val = 2;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (h_override > 0) h = h_override;
  if (w_override > 0) w = w_override;
  if (ksize_override > 0) ksize = ksize_override;
  if (stride_override > 0) stride_val = stride_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int32_t out_h =
      (ksize > 0 && stride_val > 0 && h >= ksize)
          ? ((h - ksize) / stride_val + 1)
          : 0;
  const int32_t out_w =
      (ksize > 0 && stride_val > 0 && w >= ksize)
          ? ((w - ksize) / stride_val + 1)
          : 0;
  if (out_h <= 0 || out_w <= 0) {
    std::fprintf(stderr, "Invalid MaxPool2D configuration: h=%d w=%d ksize=%d stride=%d\n",
                 h, w, ksize, stride_val);
    return 1;
  }

  const size_t in_total = static_cast<size_t>(h) * static_cast<size_t>(w);
  const size_t out_total = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
  std::vector<int32_t> h_x(in_total, 0);
  std::vector<int32_t> h_y(out_total, 0);
  for (size_t i = 0; i < in_total; ++i) {
    if ((i & 511) == 0) {
      h_x[i] = INT32_MIN;
    } else if ((i & 511) == 255) {
      h_x[i] = INT32_MAX;
    } else {
      h_x[i] = static_cast<int32_t>(((static_cast<uint32_t>(i) * 2654435761u) >> 16) & 0xFFFFu) - 32768;
    }
  }

  int32_t *d_x = nullptr, *d_y = nullptr;
  const size_t in_bytes = in_total * sizeof(int32_t);
  const size_t out_bytes = out_total * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_x, in_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, out_bytes));

  double h2d_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), in_bytes, cudaMemcpyHostToDevice)); });

  const int threads = (out_total < 256)
                          ? static_cast<int>(((out_total + 31) / 32) * 32)
                          : 256;
  int blocks = static_cast<int>((out_total + threads - 1) / threads);
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw20_maxpool2d_kernel<<<blocks, threads>>>(d_x, w, ksize, stride_val, out_h,
                                               out_w, d_y, sm_hits);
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
  timing.d2h_us = measure_once_us(
      [&]() { CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, out_bytes, cudaMemcpyDeviceToHost)); });

  VerifyStats vs;
  vs.total_elements = out_total;
  if (cli.verify) {
    const int32_t check_out_h =
        (out_total <= 262144) ? out_h : std::min(out_h, 32);
    const int32_t check_h_in = (check_out_h - 1) * stride_val + ksize;
    const size_t check_elems =
        static_cast<size_t>(check_out_h) * static_cast<size_t>(out_w);
    std::vector<int32_t> h_ref(check_elems, 0);
    int32_t ref_oh = -1, ref_ow = -1;
    MaxPool2D(h_x.data(), check_h_in, w, ksize, stride_val, h_ref.data(),
              &ref_oh, &ref_ow);
    vs.mode = (check_out_h == out_h) ? "full" : "sampled";
    vs.checked_elements = check_elems;
    vs.mismatch_count = (ref_oh == check_out_h && ref_ow == out_w) ? 0 : 1;
    for (size_t i = 0; i < check_elems; ++i) {
      if (h_y[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_y[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));

  BenchRecord rec;
  rec.case_id = "cw20_maxpool2d";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "H=" + std::to_string(h) + ",W=" + std::to_string(w) +
                   ",K=" + std::to_string(ksize) +
                   ",S=" + std::to_string(stride_val) +
                   ",Out=" + std::to_string(out_h) + "x" + std::to_string(out_w);
  rec.denom_type = "window";
  rec.denom_count = static_cast<uint64_t>(out_total);
  rec.flops = static_cast<double>(out_total) *
              static_cast<double>(ksize * ksize > 1 ? (ksize * ksize - 1) : 1);
  rec.bytes_moved = static_cast<double>(in_bytes + out_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "2D signed INT32 MaxPool2D; 1 thread per output window";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
