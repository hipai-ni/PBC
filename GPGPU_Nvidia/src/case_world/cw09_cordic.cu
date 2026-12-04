// ============================================================================
// File: backends/gpu_nv/case_world/cw09_cordic.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw09 CORDIC (fixed-point Q1.15 circular
//     CORDIC cossin + atan2, 16 iterations, int32).
//     Links directly against app/case_world/09_CORDIC/cw09_CORDIC.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void CORDIC(int32_t angle, int32_t* sin_out, int32_t* cos_out,
            int32_t* atan_out);
}

static constexpr int32_t kCordicPiQ15 = 32768;
static constexpr int32_t kCordicHpiQ15 = 16384;
static constexpr int32_t kCordicKQ15 = 19898;

__device__ __forceinline__ int32_t dev_cordic_sat32(int64_t v) {
  if (v > static_cast<int64_t>(INT32_MAX)) return INT32_MAX;
  if (v < static_cast<int64_t>(INT32_MIN)) return INT32_MIN;
  return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t dev_cordic_ashr(int32_t v, int s) {
  return static_cast<int32_t>(static_cast<int64_t>(v) >> s);
}

__device__ __forceinline__ void dev_cordic_eval(int32_t theta, int32_t* sin_out,
                                                int32_t* cos_out,
                                                int32_t* atan_out) {
  const int32_t atan_q15[16] = {8192, 4836, 2555, 1297, 651, 326, 163, 81,
                                41,   20,   10,   5,    3,   1,   1,   0};

  // cossin
  int64_t zz = static_cast<int64_t>(theta) % 65536;
  if (zz > kCordicPiQ15) zz -= 65536;
  if (zz <= -kCordicPiQ15) zz += 65536;
  int32_t z = static_cast<int32_t>(zz);
  int32_t x = kCordicKQ15;
  int32_t y = 0;

  if (z > kCordicHpiQ15) {
    z -= kCordicPiQ15;
    x = -kCordicKQ15;
  } else if (z < -kCordicHpiQ15) {
    z += kCordicPiQ15;
    x = -kCordicKQ15;
  }

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int32_t xsh = dev_cordic_ashr(x, i);
    int32_t ysh = dev_cordic_ashr(y, i);
    int32_t x_n, y_n;
    if (z >= 0) {
      x_n = dev_cordic_sat32(static_cast<int64_t>(x) - ysh);
      y_n = dev_cordic_sat32(static_cast<int64_t>(y) + xsh);
      z = dev_cordic_sat32(static_cast<int64_t>(z) - atan_q15[i]);
    } else {
      x_n = dev_cordic_sat32(static_cast<int64_t>(x) + ysh);
      y_n = dev_cordic_sat32(static_cast<int64_t>(y) - xsh);
      z = dev_cordic_sat32(static_cast<int64_t>(z) + atan_q15[i]);
    }
    x = x_n;
    y = y_n;
  }

  int32_t c_val = x;
  int32_t s_val = y;
  *cos_out = c_val;
  *sin_out = s_val;

  // atan2(s_val, c_val)
  int32_t ax = c_val;
  int32_t ay = s_val;
  int32_t az = 0;
  if (ax < 0) {
    ax = (ax == INT32_MIN) ? INT32_MAX : -ax;
    ay = (ay == INT32_MIN) ? INT32_MAX : -ay;
    az = (s_val >= 0) ? kCordicPiQ15 : -kCordicPiQ15;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int32_t xsh = dev_cordic_ashr(ax, i);
    int32_t ysh = dev_cordic_ashr(ay, i);
    int32_t x_n, y_n;
    if (ay >= 0) {
      x_n = dev_cordic_sat32(static_cast<int64_t>(ax) + ysh);
      y_n = dev_cordic_sat32(static_cast<int64_t>(ay) - xsh);
      az = dev_cordic_sat32(static_cast<int64_t>(az) + atan_q15[i]);
    } else {
      x_n = dev_cordic_sat32(static_cast<int64_t>(ax) - ysh);
      y_n = dev_cordic_sat32(static_cast<int64_t>(ay) + xsh);
      az = dev_cordic_sat32(static_cast<int64_t>(az) - atan_q15[i]);
    }
    ax = x_n;
    ay = y_n;
  }
  *atan_out = az;
}

__global__ void cw09_cordic_kernel(const int32_t* __restrict__ angles,
                                   int32_t* __restrict__ sin_out,
                                   int32_t* __restrict__ cos_out,
                                   int32_t* __restrict__ atan_out, int n,
                                   uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = idx; i < n; i += stride) {
    int32_t s = 0, c = 0, a = 0;
    dev_cordic_eval(angles[i], &s, &c, &a);
    sin_out[i] = s;
    cos_out[i] = c;
    atan_out[i] = a;
  }
}

static constexpr int SMEM_N = 2048;
static constexpr int SMEM_THREADS = 512;
static constexpr int SMEM_REPS = 64;

__global__ void cw09_cordic_smem_kernel(const int32_t* __restrict__ angles,
                                        int32_t* __restrict__ sin_out,
                                        int32_t* __restrict__ cos_out,
                                        int32_t* __restrict__ atan_out,
                                        int reps,
                                        uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_ang[SMEM_N];
  __shared__ int32_t s_sin[SMEM_N];
  __shared__ int32_t s_cos[SMEM_N];
  __shared__ int32_t s_atan[SMEM_N];

  const int tid = threadIdx.x;
  for (int i = tid; i < SMEM_N; i += SMEM_THREADS) s_ang[i] = angles[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t delta = reps - 1 - r;
    for (int i = tid; i < SMEM_N; i += SMEM_THREADS) {
      int32_t s = 0, c = 0, a = 0;
      dev_cordic_eval(s_ang[i] + delta, &s, &c, &a);
      s_sin[i] = s;
      s_cos[i] = c;
      s_atan[i] = a;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_N; i += SMEM_THREADS) {
    sin_out[i] = s_sin[i];
    cos_out[i] = s_cos[i];
    atan_out[i] = s_atan[i];
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw09_cordic (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int n = SMEM_N;
    std::vector<int32_t> h_angles(n), h_sin(n, 0), h_cos(n, 0), h_atan(n, 0);
    h_angles[0] = 0;
    h_angles[1] = 8192;
    h_angles[2] = -24576;
    h_angles[3] = 32768;
    h_angles[4] = -32768;
    h_angles[5] = 98304;
    for (int i = 6; i < n; ++i) {
      h_angles[i] = static_cast<int32_t>(((i * 997) % 131072) - 65536);
    }

    size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
    int32_t *d_angles = nullptr, *d_sin = nullptr, *d_cos = nullptr, *d_atan = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_angles, bytes));
    CUDA_CHECK(cudaMalloc(&d_sin, bytes));
    CUDA_CHECK(cudaMalloc(&d_cos, bytes));
    CUDA_CHECK(cudaMalloc(&d_atan, bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_angles, h_angles.data(), bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw09_cordic_smem_kernel<<<1, SMEM_THREADS>>>(d_angles, d_sin, d_cos, d_atan,
                                                   SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_sin.data(), d_sin, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_cos.data(), d_cos, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_atan.data(), d_atan, bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(n) * 3;
    if (cli.verify) {
      vs.mode = "full";
      vs.checked_elements = vs.total_elements;
      for (int i = 0; i < n; ++i) {
        int32_t rs = 0, rc = 0, ra = 0;
        CORDIC(h_angles[i], &rs, &rc, &ra);
        if (h_sin[i] != rs) ++vs.mismatch_count;
        if (h_cos[i] != rc) ++vs.mismatch_count;
        if (h_atan[i] != ra) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_angles));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_atan));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_ang = static_cast<uint64_t>(n) * SMEM_REPS;
    BenchRecord rec;
    rec.case_id = "cw09_cordic";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(n) + ",iter=16x2,reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "angle";
    rec.denom_count = total_ang;
    rec.flops = static_cast<double>(total_ang) * 160.0;
    rec.bytes_moved = 4.0 * static_cast<double>(bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident Q1.15 CORDIC (32 KB SMEM, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 64;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
  } else if (cli.tier == "sm1") {
    n = 1 << 16;  // 65,536 angles on 1 SM
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 1 << 22;  // 4,194,304 angles
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : (1 << 18);
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_angles(n);
  std::vector<int32_t> h_sin(n, 0), h_cos(n, 0), h_atan(n, 0);
  if (n >= 6) {
    h_angles[0] = 0;
    h_angles[1] = 8192;    // +45 deg
    h_angles[2] = -24576;  // -135 deg
    h_angles[3] = 32768;   // +pi
    h_angles[4] = -32768;  // -pi
    h_angles[5] = 98304;   // +3*pi (wrap)
  }
  for (int i = (n >= 6 ? 6 : 0); i < n; ++i) {
    h_angles[i] = static_cast<int32_t>(((i * 997) % 131072) - 65536);
  }

  size_t bytes = static_cast<size_t>(n) * sizeof(int32_t);
  int32_t *d_angles = nullptr, *d_sin = nullptr, *d_cos = nullptr,
          *d_atan = nullptr;
  CUDA_CHECK(cudaMalloc(&d_angles, bytes));
  CUDA_CHECK(cudaMalloc(&d_sin, bytes));
  CUDA_CHECK(cudaMalloc(&d_cos, bytes));
  CUDA_CHECK(cudaMalloc(&d_atan, bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(
        cudaMemcpy(d_angles, h_angles.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (n < 256) ? ((n + 31) / 32 * 32) : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw09_cordic_kernel<<<blocks, threads>>>(d_angles, d_sin, d_cos, d_atan, n,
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
    CUDA_CHECK(cudaMemcpy(h_sin.data(), d_sin, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cos.data(), d_cos, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_atan.data(), d_atan, bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n) * 3;
  if (cli.verify) {
    int check_n = (n < 1024) ? n : 1024;
    vs.mode = (check_n == n) ? "full" : "sampled_first_1024";
    vs.checked_elements = static_cast<size_t>(check_n) * 3;
    for (int i = 0; i < check_n; ++i) {
      int32_t rs = 0, rc = 0, ra = 0;
      CORDIC(h_angles[i], &rs, &rc, &ra);
      int32_t got[3] = {h_sin[i], h_cos[i], h_atan[i]};
      int32_t ref[3] = {rs, rc, ra};
      for (int c = 0; c < 3; ++c) {
        if (got[c] != ref[c]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[c]) -
                                  static_cast<double>(ref[c]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_angles));
  CUDA_CHECK(cudaFree(d_sin));
  CUDA_CHECK(cudaFree(d_cos));
  CUDA_CHECK(cudaFree(d_atan));

  BenchRecord rec;
  rec.case_id = "cw09_cordic";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n) + ",iter=16x2";
  rec.denom_type = "angle";
  rec.denom_count = static_cast<uint64_t>(n);
  // 2 passes * 16 iters * ~5 int ops/iter = ~160 ops/angle
  rec.flops = static_cast<double>(n) * 160.0;
  rec.bytes_moved = 4.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "Q1.15 circular CORDIC (cossin+atan2, 16 iters); 1 thread per angle";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
