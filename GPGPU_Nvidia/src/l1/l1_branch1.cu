// ============================================================================
// File: app/gpu/l1/l1_branch1.cu
// Description:
//     CUDA benchmark for L1 Branch1:
//       v = a[i] << shift; if (v > t) v = sat; a[i] = v;
//     Links directly against app/l1/3_branch1/l1_branch1.c (-DL1_REFERENCE_ONLY).
//     Timed kernel reads d_in and writes d_out (same 1R+1W traffic) so repeated
//     timing iterations observe identical input distributions without extra copies.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void l1_branch1(uint32_t* a, int len, uint32_t shift, uint32_t t, uint32_t sat);
}

namespace {

__device__ __forceinline__ uint32_t branch1_op(uint32_t x, uint32_t shift,
                                               uint32_t t, uint32_t sat) {
  uint32_t v = x << shift;
  return (v > t) ? sat : v;
}

__global__ void l1_branch1_scalar_kernel(const uint32_t* __restrict__ src,
                                         uint32_t* __restrict__ dst, int n,
                                         uint32_t shift, uint32_t t,
                                         uint32_t sat, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    dst[i] = branch1_op(src[i], shift, t, sat);
  }
}

__global__ void l1_branch1_vec4_kernel(const uint4* __restrict__ src4,
                                       uint4* __restrict__ dst4, int n4,
                                       uint32_t shift, uint32_t t, uint32_t sat,
                                       uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n4; i += stride) {
    uint4 a = src4[i];
    uint4 o;
    o.x = branch1_op(a.x, shift, t, sat);
    o.y = branch1_op(a.y, shift, t, sat);
    o.z = branch1_op(a.z, shift, t, sat);
    o.w = branch1_op(a.w, shift, t, sat);
    dst4[i] = o;
  }
}

constexpr int SMEM_MAX_N = 4096;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 64;

__global__ void l1_branch1_smem_kernel(const uint32_t* __restrict__ src,
                                       uint32_t* __restrict__ dst, int n,
                                       uint32_t shift, uint32_t t, uint32_t sat,
                                       int reps, uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ uint32_t s_in[SMEM_MAX_N];
  alignas(16) __shared__ uint32_t s_out[SMEM_MAX_N];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < n; i += bdim) {
    s_in[i] = src[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    const uint4* __restrict__ s_in4 = reinterpret_cast<const uint4*>(s_in);
    uint4* __restrict__ s_out4 = reinterpret_cast<uint4*>(s_out);
    if (n4 == 1024 && bdim == 512) {
      // Explicit ILP=2: issue both LDS.128 loads before compute to hide
      // shift/compare/select latency on 16-warp occupancy.
#pragma unroll 1
      for (int r = 0; r < reps; ++r) {
        uint32_t t_r = t + static_cast<uint32_t>(reps - 1 - r);
        uint4 a0 = s_in4[tid];
        uint4 a1 = s_in4[tid + 512];
        uint4 o0, o1;
        o0.x = branch1_op(a0.x, shift, t_r, sat);
        o0.y = branch1_op(a0.y, shift, t_r, sat);
        o0.z = branch1_op(a0.z, shift, t_r, sat);
        o0.w = branch1_op(a0.w, shift, t_r, sat);
        o1.x = branch1_op(a1.x, shift, t_r, sat);
        o1.y = branch1_op(a1.y, shift, t_r, sat);
        o1.z = branch1_op(a1.z, shift, t_r, sat);
        o1.w = branch1_op(a1.w, shift, t_r, sat);
        s_out4[tid] = o0;
        s_out4[tid + 512] = o1;
        asm volatile("" ::: "memory");
      }
    } else if (n4 == 1024 && bdim == 256) {
#pragma unroll 1
      for (int r = 0; r < reps; ++r) {
        uint32_t t_r = t + static_cast<uint32_t>(reps - 1 - r);
        uint4 a0 = s_in4[tid];
        uint4 a1 = s_in4[tid + 256];
        uint4 a2 = s_in4[tid + 512];
        uint4 a3 = s_in4[tid + 768];
        uint4 o0, o1, o2, o3;
        o0.x = branch1_op(a0.x, shift, t_r, sat);
        o0.y = branch1_op(a0.y, shift, t_r, sat);
        o0.z = branch1_op(a0.z, shift, t_r, sat);
        o0.w = branch1_op(a0.w, shift, t_r, sat);
        o1.x = branch1_op(a1.x, shift, t_r, sat);
        o1.y = branch1_op(a1.y, shift, t_r, sat);
        o1.z = branch1_op(a1.z, shift, t_r, sat);
        o1.w = branch1_op(a1.w, shift, t_r, sat);
        o2.x = branch1_op(a2.x, shift, t_r, sat);
        o2.y = branch1_op(a2.y, shift, t_r, sat);
        o2.z = branch1_op(a2.z, shift, t_r, sat);
        o2.w = branch1_op(a2.w, shift, t_r, sat);
        o3.x = branch1_op(a3.x, shift, t_r, sat);
        o3.y = branch1_op(a3.y, shift, t_r, sat);
        o3.z = branch1_op(a3.z, shift, t_r, sat);
        o3.w = branch1_op(a3.w, shift, t_r, sat);
        s_out4[tid] = o0;
        s_out4[tid + 256] = o1;
        s_out4[tid + 512] = o2;
        s_out4[tid + 768] = o3;
        asm volatile("" ::: "memory");
      }
    } else {
#pragma unroll 1
      for (int r = 0; r < reps; ++r) {
        uint32_t t_r = t + static_cast<uint32_t>(reps - 1 - r);
        for (int i = tid; i < n4; i += bdim) {
          uint4 a = s_in4[i];
          uint4 o;
          o.x = branch1_op(a.x, shift, t_r, sat);
          o.y = branch1_op(a.y, shift, t_r, sat);
          o.z = branch1_op(a.z, shift, t_r, sat);
          o.w = branch1_op(a.w, shift, t_r, sat);
          s_out4[i] = o;
        }
        asm volatile("" ::: "memory");
      }
    }
  } else {
#pragma unroll 1
    for (int r = 0; r < reps; ++r) {
      uint32_t t_r = t + static_cast<uint32_t>(reps - 1 - r);
      for (int i = tid; i < n; i += bdim) {
        s_out[i] = branch1_op(s_in[i], shift, t_r, sat);
      }
      asm volatile("" ::: "memory");
    }
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < n; i += bdim) {
    dst[i] = s_out[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  uint32_t shift = 1u;
  uint32_t thresh = 512u;
  uint32_t sat = 0x5555ffffu;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else if (arg == "--shift" && i + 1 < argc) {
      shift = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
    } else if (arg == "--threshold" && i + 1 < argc) {
      thresh = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for l1_branch1\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  int n = 32;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 32;
  } else if (cli.tier == "smem") {
    n = SMEM_MAX_N;
    default_grid_cap = 1;
  } else if (cli.tier == "sm1") {
    n = 1 << 18;  // 262,144 elements on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 24;  // 16,777,216 elements
  } else if (cli.tier == "custom") {
    n = (n_ov > 0) ? n_ov : (1 << 20);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  if (cli.tier == "smem" && n > SMEM_MAX_N) {
    std::fprintf(stderr, "--n %d exceeds SMEM_MAX_N (%d) for --tier smem\n", n,
                 SMEM_MAX_N);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<uint32_t> h_in(n), h_out(n, 0u);
  if (cli.tier == "upu" && n == 32) {
    for (int i = 0; i < 32; ++i) h_in[i] = 250u + static_cast<uint32_t>(i);
  } else {
    for (int i = 0; i < n; ++i) {
      // Mix below-threshold, above-threshold, and MSB wrap-to-zero values.
      int r = i % 16;
      if (r == 0) {
        h_in[i] = 0x80000000u;  // << 1 wraps to 0 (<= t)
      } else if (r == 1) {
        h_in[i] = 0x40000000u;  // << 1 -> 0x80000000 (> t -> sat)
      } else {
        h_in[i] = 248u + static_cast<uint32_t>(r);
      }
    }
  }

  uint32_t *d_in = nullptr, *d_out = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  });

  const bool is_smem = (cli.tier == "smem");
  const bool use_vec4 = (!is_smem && n >= 4 && (n % 4 == 0));
  const int work_items = use_vec4 ? (n / 4) : n;
  const int default_threads =
      is_smem ? SMEM_THREADS
              : ((work_items < 256) ? ((work_items + 31) / 32 * 32) : 256);
  const int threads = (cli.block_size > 0) ? cli.block_size : default_threads;
  int blocks = is_smem ? 1 : ((work_items + threads - 1) / threads);
  if (!is_smem) {
    if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
    if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
    if (blocks < 1) blocks = 1;
  }

  int active_sms = 1;
  double smem_hw_cycles = 0.0;
  TimingStats timing;

  if (is_smem) {
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    auto launch_smem = [&]() {
      l1_branch1_smem_kernel<<<1, threads>>>(d_in, d_out, n, shift, thresh,
                                             sat, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int w = 0; w < cli.warmup; ++w) {
      launch_smem();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int runs = (cli.iters > 0) ? cli.iters : 1;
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
    CUDA_CHECK(cudaFree(d_cyc));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    size_t mid = us_samples.size() / 2;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = (us_samples.size() % 2 == 1)
                           ? us_samples[mid]
                           : 0.5 * (us_samples[mid - 1] + us_samples[mid]);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];

    smem_hw_cycles = (cyc_samples.size() % 2 == 1)
                         ? cyc_samples[mid]
                         : 0.5 * (cyc_samples[mid - 1] + cyc_samples[mid]);
    active_sms = 1;
  } else {
    auto launch = [&](uint32_t* sm_hits) {
      if (use_vec4) {
        l1_branch1_vec4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const uint4*>(d_in), reinterpret_cast<uint4*>(d_out),
            n / 4, shift, thresh, sat, sm_hits);
      } else {
        l1_branch1_scalar_kernel<<<blocks, threads>>>(d_in, d_out, n, shift,
                                                      thresh, sat, sm_hits);
      }
      CUDA_CHECK(cudaGetLastError());
    };

    SmProbeBuffer sm_probe;
    sm_probe.init(dev.total_sms);
    launch(sm_probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active_sms = sm_probe.count_active_sms(dev.total_sms);
    sm_probe.destroy();

    timing =
        measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d_us;
  timing.d2h_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n);
  if (cli.verify) {
    std::vector<uint32_t> h_ref = h_in;
    l1_branch1(h_ref.data(), n, shift, thresh, sat);
    vs.mode = "full";
    vs.checked_elements = static_cast<size_t>(n);
    for (int i = 0; i < n; ++i) {
      if (h_out[i] != h_ref[i]) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_out[i]) -
                                static_cast<double>(h_ref[i]));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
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
  rec.case_id = "l1_branch1";
  rec.suite = "l1";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc =
      is_smem
          ? ("N=" + std::to_string(n) + ",shift=" + std::to_string(shift) +
             ",reps=" + std::to_string(SMEM_REPS))
          : ("N=" + std::to_string(n) + ",shift=" + std::to_string(shift));
  rec.denom_type = "input";
  rec.denom_count = is_smem
                        ? (static_cast<uint64_t>(SMEM_REPS) *
                           static_cast<uint64_t>(n))
                        : static_cast<uint64_t>(n);
  rec.flops = 2.0 * static_cast<double>(rec.denom_count);  // shift + compare/select
  rec.bytes_moved = is_smem
                        ? (2.0 * static_cast<double>(SMEM_REPS) *
                           static_cast<double>(bytes))
                        : (2.0 * static_cast<double>(bytes));
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.smem_hw_cycles = smem_hw_cycles;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = is_smem
                  ? ("in-SMEM/LDS vec4 compute (grid=1, block=" +
                     std::to_string(threads) + ", 64 reps, clock64)")
                  : "shift-left + unsigned saturate (predicated select); out-of-place d_in->d_out preserves input across timed iters";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
