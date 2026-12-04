#ifndef SWD_GPU_BENCH_CUH
#define SWD_GPU_BENCH_CUH

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Map CUDA runtime identifiers to native HIP runtime
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaSetDevice hipSetDevice
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime

#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F

// Wave32 warp shuffle bridges for RDNA 4 (gfx1200)
#ifndef __shfl_down_sync
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int, T val, unsigned int delta, int width = 32) {
  return __shfl_down(val, delta, width);
}
#endif

#ifndef __shfl_up_sync
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int, T val, unsigned int delta, int width = 32) {
  return __shfl_up(val, delta, width);
}
#endif

#ifndef __shfl_sync
template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned int, T val, int src_lane, int width = 32) {
  return __shfl(val, src_lane, width);
}
#endif

#ifndef __shfl_xor_sync
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int, T val, int lane_mask, int width = 32) {
  return __shfl_xor(val, lane_mask, width);
}
#endif

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    hipError_t err__ = (call);                                                 \
    if (err__ != hipSuccess) {                                                 \
      std::fprintf(stderr, "HIP error at %s:%d (%s): %s\n", __FILE__,          \
                   __LINE__, #call, hipGetErrorString(err__));                 \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

struct GpuArchInfo {
  const char* arch_name;
  int fp32_cores_per_sm;   // per CU on AMD
  int int32_cores_per_sm;  // per CU on AMD
  int tensor_cores_per_sm; // AI/WMMA units per CU on AMD
  bool has_tf32;
  bool known;
};

inline GpuArchInfo lookup_amd_arch(const char* gcn_arch) {
  std::string g(gcn_arch ? gcn_arch : "");
  if (g.rfind("gfx12", 0) == 0) {
    return {"RDNA4-gfx1200", 64, 64, 2, false, true};
  }
  if (g.rfind("gfx11", 0) == 0) {
    return {"RDNA3", 64, 64, 2, false, true};
  }
  if (g.rfind("gfx10", 0) == 0) {
    return {"RDNA2", 64, 64, 0, false, true};
  }
  return {"AMDGPU", 64, 64, 0, false, false};
}

struct GpuDeviceSummary {
  int device_id = 0;
  std::string name;
  std::string gcn_arch;
  int major = 0;
  int minor = 0;
  int total_sms = 0;  // Physical CUs (on RDNA3/4: 2 * multiProcessorCount WGPs)
  int sm_clock_khz = 0;
  int mem_clock_khz = 0;
  int mem_bus_width = 0;
  size_t total_global_mem = 0;
  size_t l2_cache_bytes = 0;
  GpuArchInfo arch{"AMDGPU", 64, 64, 2, false, true};
};

inline GpuDeviceSummary query_gpu_device(int device_id = 0) {
  CUDA_CHECK(hipSetDevice(device_id));
  hipDeviceProp_t prop{};
  CUDA_CHECK(hipGetDeviceProperties(&prop, device_id));

  GpuDeviceSummary s;
  s.device_id = device_id;
  s.name = prop.name;
  s.gcn_arch = prop.gcnArchName;
  s.major = prop.major;
  s.minor = prop.minor;
  bool is_rdna = (s.gcn_arch.rfind("gfx10", 0) == 0 ||
                  s.gcn_arch.rfind("gfx11", 0) == 0 ||
                  s.gcn_arch.rfind("gfx12", 0) == 0);
  s.total_sms = is_rdna ? (prop.multiProcessorCount * 2) : prop.multiProcessorCount;
  s.sm_clock_khz = prop.clockRate;
  s.mem_clock_khz = prop.memoryClockRate;
  s.mem_bus_width = prop.memoryBusWidth;
  s.total_global_mem = prop.totalGlobalMem;
  s.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
  s.arch = lookup_amd_arch(prop.gcnArchName);
  return s;
}

// Portable CU/block footprint probe (avoids PTX %smid on AMDGPU):
// Records active block slots capped at capacity (exact for 1-block / small grids,
// upper-bounded to total_cus when grid >= total_cus).
__device__ __forceinline__ void bench_record_sm(uint32_t* sm_hits) {
  if (sm_hits != nullptr && threadIdx.x == 0 && threadIdx.y == 0 &&
      threadIdx.z == 0) {
    unsigned int bid =
        blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    atomicAdd(&sm_hits[bid & 255u], 1u);
  }
}

struct SmProbeBuffer {
  uint32_t* d_hits = nullptr;
  int capacity = 256;

  void init(int total_sms) {
    capacity = (total_sms > 256) ? total_sms : 256;
    CUDA_CHECK(hipMalloc(&d_hits, sizeof(uint32_t) * capacity));
    reset();
  }

  void reset() {
    if (d_hits) {
      CUDA_CHECK(hipMemset(d_hits, 0, sizeof(uint32_t) * capacity));
    }
  }

  int count_active_sms(int total_sms) const {
    if (!d_hits) return 0;
    std::vector<uint32_t> h_hits(capacity, 0u);
    CUDA_CHECK(hipMemcpy(h_hits.data(), d_hits, sizeof(uint32_t) * capacity,
                         hipMemcpyDeviceToHost));
    int active_blocks = 0;
    for (int i = 0; i < capacity; ++i) {
      if (h_hits[i] > 0) ++active_blocks;
    }
    if (active_blocks <= 0) return 0;
    return (active_blocks < total_sms) ? active_blocks : total_sms;
  }

  void destroy() {
    if (d_hits) {
      hipFree(d_hits);
      d_hits = nullptr;
    }
  }
};

struct TimingStats {
  double min_us = 0.0;
  double median_us = 0.0;
  double mean_us = 0.0;
  double p95_us = 0.0;
  double h2d_us = 0.0;
  double d2h_us = 0.0;
  double hw_cycles_min = 0.0;
  double hw_cycles_median = 0.0;
  double live_shader_mhz = 0.0;
};

__global__ inline void swd_amd_measure_sclk_kernel(uint64_t* out_delta_clk,
                                                   uint64_t* out_delta_wall,
                                                   float* sink) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t c0 = static_cast<uint64_t>(clock64());
    uint64_t w0 = static_cast<uint64_t>(wall_clock64());
    float acc = 1.0001f;
    for (int i = 0; i < 4096; ++i) {
      acc = fmaf(acc, 1.000001f, 0.000001f);
    }
    uint64_t c1 = static_cast<uint64_t>(clock64());
    uint64_t w1 = static_cast<uint64_t>(wall_clock64());
    out_delta_clk[0] = (c1 >= c0) ? (c1 - c0) : 0ULL;
    out_delta_wall[0] = (w1 >= w0) ? (w1 - w0) : 0ULL;
    sink[0] = acc;
  }
}

template <typename Fn>
inline TimingStats measure_kernel_us(Fn&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(hipDeviceSynchronize());

  std::vector<double> samples;
  std::vector<double> freq_samples;
  int runs = (iters > 0) ? iters : 1;
  samples.reserve(runs);
  freq_samples.reserve(runs);

  uint64_t* d_clk = nullptr;
  uint64_t* d_wall = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(hipMalloc(&d_clk, sizeof(uint64_t)));
  CUDA_CHECK(hipMalloc(&d_wall, sizeof(uint64_t)));
  CUDA_CHECK(hipMalloc(&d_sink, sizeof(float)));

  int wall_clk_khz = 100000;
  hipDeviceGetAttribute(&wall_clk_khz, hipDeviceAttributeWallClockRate, 0);
  if (wall_clk_khz <= 0) wall_clk_khz = 100000;
  double wall_mhz = static_cast<double>(wall_clk_khz) / 1000.0;

  hipEvent_t ev_start, ev_stop;
  CUDA_CHECK(hipEventCreate(&ev_start));
  CUDA_CHECK(hipEventCreate(&ev_stop));

  for (int i = 0; i < runs; ++i) {
    CUDA_CHECK(hipEventRecord(ev_start));
    fn();
    CUDA_CHECK(hipEventRecord(ev_stop));
    // Immediately sample live shader clock on a single CU (same thread, zero cross-SE skew)
    swd_amd_measure_sclk_kernel<<<1, 1>>>(d_clk, d_wall, d_sink);
    CUDA_CHECK(hipDeviceSynchronize());
    float ms = 0.0f;
    CUDA_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
    samples.push_back(static_cast<double>(ms) * 1000.0);

    uint64_t hc = 0, hw = 0;
    CUDA_CHECK(hipMemcpy(&hc, d_clk, sizeof(uint64_t), hipMemcpyDeviceToHost));
    CUDA_CHECK(hipMemcpy(&hw, d_wall, sizeof(uint64_t), hipMemcpyDeviceToHost));
    if (hc > 0 && hw > 0) {
      double mhz = (static_cast<double>(hc) / static_cast<double>(hw)) * wall_mhz;
      if (mhz > 100.0 && mhz < 6000.0) {
        freq_samples.push_back(mhz);
      }
    }
  }

  CUDA_CHECK(hipEventDestroy(ev_start));
  CUDA_CHECK(hipEventDestroy(ev_stop));
  CUDA_CHECK(hipFree(d_clk));
  CUDA_CHECK(hipFree(d_wall));
  CUDA_CHECK(hipFree(d_sink));

  std::sort(samples.begin(), samples.end());
  if (!freq_samples.empty()) std::sort(freq_samples.begin(), freq_samples.end());
  double sum = 0.0;
  for (double v : samples) sum += v;

  TimingStats st;
  st.min_us = samples.front();
  st.mean_us = sum / static_cast<double>(samples.size());
  size_t mid = samples.size() / 2;
  st.median_us = (samples.size() % 2 == 1)
                     ? samples[mid]
                     : 0.5 * (samples[mid - 1] + samples[mid]);
  size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * samples.size())) - 1;
  if (p95_idx >= samples.size()) p95_idx = samples.size() - 1;
  st.p95_us = samples[p95_idx];

  if (!freq_samples.empty()) {
    st.live_shader_mhz = freq_samples[freq_samples.size() / 2];
    st.hw_cycles_min = st.min_us * st.live_shader_mhz;
    st.hw_cycles_median = st.median_us * st.live_shader_mhz;
  }
  return st;
}

template <typename Fn>
inline double measure_once_us(Fn&& fn) {
  hipEvent_t ev_start, ev_stop;
  CUDA_CHECK(hipEventCreate(&ev_start));
  CUDA_CHECK(hipEventCreate(&ev_stop));
  CUDA_CHECK(hipEventRecord(ev_start));
  fn();
  CUDA_CHECK(hipEventRecord(ev_stop));
  CUDA_CHECK(hipEventSynchronize(ev_stop));
  float ms = 0.0f;
  CUDA_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
  CUDA_CHECK(hipEventDestroy(ev_start));
  CUDA_CHECK(hipEventDestroy(ev_stop));
  return static_cast<double>(ms) * 1000.0;
}

struct VerifyStats {
  bool passed = false;
  std::string mode = "skipped";
  size_t checked_elements = 0;
  size_t total_elements = 0;
  size_t mismatch_count = 0;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
};

struct CommonCli {
  std::string tier = "full";
  std::string impl = "cuda_core";
  int warmup = 5;
  int iters = 20;
  int verify = 1;
  int grid_cap = 0;
  int block_size = 0;
  int device = 0;
  bool json_only = false;
  bool ncu_mode = false;
};

inline bool parse_common_flag(int argc, char** argv, int& i, CommonCli& cli) {
  std::string arg = argv[i];
  auto need_val = [&]() -> const char* {
    if (i + 1 >= argc) {
      std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
      std::exit(1);
    }
    return argv[++i];
  };
  if (arg == "--tier") { cli.tier = need_val(); return true; }
  if (arg == "--impl") { cli.impl = need_val(); return true; }
  if (arg == "--warmup") { cli.warmup = std::atoi(need_val()); return true; }
  if (arg == "--iters") { cli.iters = std::atoi(need_val()); return true; }
  if (arg == "--verify") { cli.verify = std::atoi(need_val()); return true; }
  if (arg == "--grid-cap") { cli.grid_cap = std::atoi(need_val()); return true; }
  if (arg == "--block-size") { cli.block_size = std::atoi(need_val()); return true; }
  if (arg == "--device") { cli.device = std::atoi(need_val()); return true; }
  if (arg == "--json") { cli.json_only = true; return true; }
  if (arg == "--ncu-mode") { cli.ncu_mode = true; return true; }
  return false;
}

inline std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c; break;
    }
  }
  return out;
}

struct BenchRecord {
  std::string case_id;
  std::string suite;
  std::string tier;
  std::string impl;
  std::string precision;
  bool uses_tensor_core_expected = false;
  std::string shape_desc;
  std::string denom_type;
  uint64_t denom_count = 0;
  double flops = 0.0;
  double bytes_moved = 0.0;
  std::string grid_dim;
  std::string block_dim;
  int active_sms = -1;
  double smem_hw_cycles = 0.0;  // Optional: pure in-LDS clock64() cycles (for tier=smem)
  TimingStats timing;
  VerifyStats verify;
  std::string notes;
};

inline void emit_bench_result(const GpuDeviceSummary& dev,
                              const BenchRecord& rec, bool json_only) {
  int reported_active_sms = rec.active_sms;
  int effective_sms_for_cores =
      (reported_active_sms > 0) ? reported_active_sms : dev.total_sms;

  int active_fp32_cores = effective_sms_for_cores * dev.arch.fp32_cores_per_sm;
  int active_int32_cores = effective_sms_for_cores * dev.arch.int32_cores_per_sm;
  int active_tensor_cores =
      rec.uses_tensor_core_expected
          ? (effective_sms_for_cores * dev.arch.tensor_cores_per_sm)
          : 0;
  int total_fp32_cores = dev.total_sms * dev.arch.fp32_cores_per_sm;
  int total_int32_cores = dev.total_sms * dev.arch.int32_cores_per_sm;
  int total_tensor_cores = dev.total_sms * dev.arch.tensor_cores_per_sm;

  double est_cycles_prop =
      rec.timing.median_us * (static_cast<double>(dev.sm_clock_khz) / 1000.0);
  double cyc_per_item_prop =
      (rec.denom_count > 0)
          ? (est_cycles_prop / static_cast<double>(rec.denom_count))
          : 0.0;
  double gflops = (rec.timing.median_us > 0.0 && rec.flops > 0.0)
                      ? (rec.flops / (rec.timing.median_us * 1e3))
                      : 0.0;
  double gbps = (rec.timing.median_us > 0.0 && rec.bytes_moved > 0.0)
                    ? (rec.bytes_moved / (rec.timing.median_us * 1e3))
                    : 0.0;

  if (!json_only) {
    std::printf(
        "[%s] tier=%s impl=%s prec=%s shape=%s verify=%s(max_abs=%.3e) "
        "median=%.3f us est_cyc=%.1f cyc/item=%.6f active_cu=%d/%d GB/s=%.1f\n",
        rec.case_id.c_str(), rec.tier.c_str(), rec.impl.c_str(),
        rec.precision.c_str(), rec.shape_desc.c_str(),
        rec.verify.passed ? "PASS" : "FAIL", rec.verify.max_abs_err,
        rec.timing.median_us, est_cycles_prop, cyc_per_item_prop,
        reported_active_sms, dev.total_sms, gbps);
  }

  std::printf(
      "BENCH_JSON: {"
      "\"case_id\":\"%s\",\"suite\":\"%s\",\"tier\":\"%s\",\"impl\":\"%s\","
      "\"precision\":\"%s\",\"uses_tensor_core_expected\":%s,"
      "\"shape_desc\":\"%s\",\"denom_type\":\"%s\",\"denom_count\":%llu,"
      "\"flops\":%.1f,\"bytes_moved\":%.1f,\"grid_dim\":\"%s\",\"block_dim\":\"%s\","
      "\"gpu_name\":\"%s\",\"gpu_arch\":\"%s\",\"gcn_arch\":\"%s\","
      "\"compute_capability\":\"%d.%d\",\"total_sms\":%d,\"active_sms\":%d,"
      "\"fp32_cores_per_sm\":%d,\"int32_cores_per_sm\":%d,\"tensor_cores_per_sm\":%d,"
      "\"total_fp32_cores\":%d,\"total_int32_cores\":%d,\"total_tensor_cores\":%d,"
      "\"active_fp32_cores\":%d,\"active_int32_cores\":%d,\"active_tensor_cores\":%d,"
      "\"sm_clock_mhz_prop\":%.3f,\"live_shader_mhz\":%.3f,"
      "\"kernel_min_us\":%.4f,\"kernel_median_us\":%.4f,"
      "\"kernel_mean_us\":%.4f,\"kernel_p95_us\":%.4f,\"h2d_us\":%.4f,\"d2h_us\":%.4f,"
      "\"smem_hw_cycles\":%.2f,\"hw_cycles_min\":%.2f,\"hw_cycles_median\":%.2f,"
      "\"est_cycles_prop\":%.2f,\"est_cyc_per_item_prop\":%.8f,"
      "\"effective_gflops\":%.4f,\"effective_gbps\":%.4f,"
      "\"verify_pass\":%s,\"verify_mode\":\"%s\",\"checked_elements\":%zu,"
      "\"total_elements\":%zu,\"mismatch_count\":%zu,"
      "\"max_abs_err\":%.6e,\"max_rel_err\":%.6e,\"notes\":\"%s\"}\n",
      json_escape(rec.case_id).c_str(), json_escape(rec.suite).c_str(),
      json_escape(rec.tier).c_str(), json_escape(rec.impl).c_str(),
      json_escape(rec.precision).c_str(),
      rec.uses_tensor_core_expected ? "true" : "false",
      json_escape(rec.shape_desc).c_str(), json_escape(rec.denom_type).c_str(),
      static_cast<unsigned long long>(rec.denom_count), rec.flops,
      rec.bytes_moved, json_escape(rec.grid_dim).c_str(),
      json_escape(rec.block_dim).c_str(), json_escape(dev.name).c_str(),
      json_escape(dev.arch.arch_name).c_str(), json_escape(dev.gcn_arch).c_str(),
      dev.major, dev.minor, dev.total_sms, reported_active_sms,
      dev.arch.fp32_cores_per_sm, dev.arch.int32_cores_per_sm,
      dev.arch.tensor_cores_per_sm, total_fp32_cores, total_int32_cores,
      total_tensor_cores, active_fp32_cores, active_int32_cores,
      active_tensor_cores, static_cast<double>(dev.sm_clock_khz) / 1000.0,
      rec.timing.live_shader_mhz,
      rec.timing.min_us, rec.timing.median_us, rec.timing.mean_us,
      rec.timing.p95_us, rec.timing.h2d_us, rec.timing.d2h_us,
      rec.smem_hw_cycles, rec.timing.hw_cycles_min, rec.timing.hw_cycles_median,
      est_cycles_prop,
      cyc_per_item_prop, gflops, gbps, rec.verify.passed ? "true" : "false",
      json_escape(rec.verify.mode).c_str(), rec.verify.checked_elements,
      rec.verify.total_elements, rec.verify.mismatch_count,
      rec.verify.max_abs_err, rec.verify.max_rel_err,
      json_escape(rec.notes).c_str());
}

#endif  // SWD_GPU_BENCH_CUH
