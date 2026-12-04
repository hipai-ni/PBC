// ============================================================================
// File: gpu_bench.cuh
// Description:
//     Shared CUDA benchmark harness for L1 and AIHot GPU evaluation.
//     Provides:
//       - GPU architecture topology lookup (SM / FP32 / INT32 / Tensor Cores)
//       - Zero-overhead active SM probing (%smid) in a dedicated probe pass
//       - Warmup + multi-iteration cudaEvent timing (min/median/mean/p95)
//       - Standardized CLI option parsing and single-line JSON result output
// ============================================================================

#ifndef SWD_GPU_BENCH_CUH
#define SWD_GPU_BENCH_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__,         \
                   __LINE__, #call, cudaGetErrorString(err__));                \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

struct GpuArchInfo {
  const char* arch_name;
  int fp32_cores_per_sm;
  int int32_cores_per_sm;
  int tensor_cores_per_sm;
  bool has_tf32;
  bool known;
};

inline GpuArchInfo lookup_gpu_arch(int major, int minor) {
  int sm = major * 10 + minor;
  switch (sm) {
    case 70:
      return {"Volta", 64, 64, 8, false, true};
    case 72:
      return {"Volta-Xavier", 64, 64, 8, false, true};
    case 75:
      return {"Turing", 64, 64, 8, false, true};
    case 80:
      return {"Ampere-GA100", 64, 64, 4, true, true};
    case 86:
      return {"Ampere-GA10x", 128, 64, 4, true, true};
    case 87:
      return {"Ampere-Orin", 128, 64, 4, true, true};
    case 89:
      return {"Ada-Lovelace", 128, 64, 4, true, true};
    case 90:
      return {"Hopper", 128, 64, 4, true, true};
    case 100:
      return {"Blackwell-DC", 128, 64, 4, true, true};
    case 120:
      return {"Blackwell-GeForce", 128, 128, 4, true, true};
    default:
      if (major == 6) {
        return {"Pascal", (minor == 0) ? 64 : 128, (minor == 0) ? 64 : 128, 0,
                false, true};
      }
      return {"Unknown", 0, 0, 0, (major >= 8), false};
  }
}

struct GpuDeviceSummary {
  int device_id = 0;
  std::string name;
  int major = 0;
  int minor = 0;
  int total_sms = 0;
  int sm_clock_khz = 0;
  int mem_clock_khz = 0;
  int mem_bus_width = 0;
  size_t total_global_mem = 0;
  size_t l2_cache_bytes = 0;
  GpuArchInfo arch{"Unknown", 0, 0, 0, false, false};
};

inline GpuDeviceSummary query_gpu_device(int device_id = 0) {
  CUDA_CHECK(cudaSetDevice(device_id));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

  GpuDeviceSummary s;
  s.device_id = device_id;
  s.name = prop.name;
  s.major = prop.major;
  s.minor = prop.minor;
  s.total_sms = prop.multiProcessorCount;
  CUDA_CHECK(cudaDeviceGetAttribute(&s.sm_clock_khz, cudaDevAttrClockRate,
                                    device_id));
  CUDA_CHECK(cudaDeviceGetAttribute(&s.mem_clock_khz,
                                    cudaDevAttrMemoryClockRate, device_id));
  s.mem_bus_width = prop.memoryBusWidth;
  s.total_global_mem = prop.totalGlobalMem;
  s.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
  s.arch = lookup_gpu_arch(prop.major, prop.minor);
  return s;
}

// Device helper: call inside kernel only during the single SM-probe pass
// (pass nullptr during timed iterations so there is zero atomic overhead).
__device__ __forceinline__ void bench_record_sm(uint32_t* sm_hits) {
  if (sm_hits != nullptr && threadIdx.x == 0 && threadIdx.y == 0 &&
      threadIdx.z == 0) {
    unsigned int smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    atomicAdd(&sm_hits[smid], 1u);
  }
}

struct SmProbeBuffer {
  uint32_t* d_hits = nullptr;
  int capacity = 256;

  void init(int total_sms) {
    capacity = (total_sms > 256) ? total_sms : 256;
    CUDA_CHECK(cudaMalloc(&d_hits, sizeof(uint32_t) * capacity));
    reset();
  }

  void reset() {
    if (d_hits) {
      CUDA_CHECK(cudaMemset(d_hits, 0, sizeof(uint32_t) * capacity));
    }
  }

  int count_active_sms(int total_sms) const {
    if (!d_hits) return 0;
    std::vector<uint32_t> h_hits(capacity, 0u);
    CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, sizeof(uint32_t) * capacity,
                          cudaMemcpyDeviceToHost));
    int active = 0;
    int limit = (total_sms < capacity) ? total_sms : capacity;
    for (int i = 0; i < limit; ++i) {
      if (h_hits[i] > 0) ++active;
    }
    return active;
  }

  void destroy() {
    if (d_hits) {
      cudaFree(d_hits);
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
};

template <typename Fn>
inline TimingStats measure_kernel_us(Fn&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> samples;
  samples.reserve(iters > 0 ? iters : 1);

  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  int runs = (iters > 0) ? iters : 1;
  for (int i = 0; i < runs; ++i) {
    CUDA_CHECK(cudaEventRecord(ev_start));
    fn();
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    samples.push_back(static_cast<double>(ms) * 1000.0);
  }

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));

  std::sort(samples.begin(), samples.end());
  double sum = 0.0;
  for (double v : samples) sum += v;

  TimingStats st;
  st.min_us = samples.front();
  st.mean_us = sum / static_cast<double>(samples.size());
  size_t mid = samples.size() / 2;
  if (samples.size() % 2 == 1) {
    st.median_us = samples[mid];
  } else {
    st.median_us = 0.5 * (samples[mid - 1] + samples[mid]);
  }
  size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * samples.size())) - 1;
  if (p95_idx >= samples.size()) p95_idx = samples.size() - 1;
  st.p95_us = samples[p95_idx];
  return st;
}

template <typename Fn>
inline double measure_once_us(Fn&& fn) {
  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));
  CUDA_CHECK(cudaEventRecord(ev_start));
  fn();
  CUDA_CHECK(cudaEventRecord(ev_stop));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));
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
  int iters = 30;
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
  if (arg == "--tier") {
    cli.tier = need_val();
    return true;
  }
  if (arg == "--impl") {
    cli.impl = need_val();
    return true;
  }
  if (arg == "--warmup") {
    cli.warmup = std::atoi(need_val());
    return true;
  }
  if (arg == "--iters") {
    cli.iters = std::atoi(need_val());
    return true;
  }
  if (arg == "--verify") {
    cli.verify = std::atoi(need_val());
    return true;
  }
  if (arg == "--grid-cap") {
    cli.grid_cap = std::atoi(need_val());
    return true;
  }
  if (arg == "--block-size") {
    cli.block_size = std::atoi(need_val());
    return true;
  }
  if (arg == "--device") {
    cli.device = std::atoi(need_val());
    return true;
  }
  if (arg == "--json") {
    cli.json_only = true;
    return true;
  }
  if (arg == "--ncu-mode") {
    cli.ncu_mode = true;
    return true;
  }
  return false;
}

inline std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
        break;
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
  int active_sms = -1;  // -1 means library/black-box kernel not probed via %smid
  double smem_hw_cycles = 0.0;  // Optional: pure in-SMEM clock64() cycles (for tier=smem)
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
  int active_int32_cores =
      effective_sms_for_cores * dev.arch.int32_cores_per_sm;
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
        "[%s] tier=%s impl=%s prec=%s shape=%s verify=%s(%s max_abs=%.3e "
        "max_rel=%.3e) median=%.3f us est_cyc(prop)=%.1f cyc/item=%.6f "
        "active_sm=%d/%d GFLOP/s=%.2f GB/s=%.2f\n",
        rec.case_id.c_str(), rec.tier.c_str(), rec.impl.c_str(),
        rec.precision.c_str(), rec.shape_desc.c_str(),
        rec.verify.passed ? "PASS" : "FAIL", rec.verify.mode.c_str(),
        rec.verify.max_abs_err, rec.verify.max_rel_err, rec.timing.median_us,
        est_cycles_prop, cyc_per_item_prop, reported_active_sms, dev.total_sms,
        gflops, gbps);
  }

  std::printf(
      "BENCH_JSON: {"
      "\"case_id\":\"%s\","
      "\"suite\":\"%s\","
      "\"tier\":\"%s\","
      "\"impl\":\"%s\","
      "\"precision\":\"%s\","
      "\"uses_tensor_core_expected\":%s,"
      "\"shape_desc\":\"%s\","
      "\"denom_type\":\"%s\","
      "\"denom_count\":%llu,"
      "\"flops\":%.1f,"
      "\"bytes_moved\":%.1f,"
      "\"grid_dim\":\"%s\","
      "\"block_dim\":\"%s\","
      "\"gpu_name\":\"%s\","
      "\"gpu_arch\":\"%s\","
      "\"compute_capability\":\"%d.%d\","
      "\"total_sms\":%d,"
      "\"active_sms\":%d,"
      "\"fp32_cores_per_sm\":%d,"
      "\"int32_cores_per_sm\":%d,"
      "\"tensor_cores_per_sm\":%d,"
      "\"total_fp32_cores\":%d,"
      "\"total_int32_cores\":%d,"
      "\"total_tensor_cores\":%d,"
      "\"active_fp32_cores\":%d,"
      "\"active_int32_cores\":%d,"
      "\"active_tensor_cores\":%d,"
      "\"sm_clock_mhz_prop\":%.3f,"
      "\"kernel_min_us\":%.4f,"
      "\"kernel_median_us\":%.4f,"
      "\"kernel_mean_us\":%.4f,"
      "\"kernel_p95_us\":%.4f,"
      "\"h2d_us\":%.4f,"
      "\"d2h_us\":%.4f,"
      "\"smem_hw_cycles\":%.2f,"
      "\"est_cycles_prop\":%.2f,"
      "\"est_cyc_per_item_prop\":%.8f,"
      "\"effective_gflops\":%.4f,"
      "\"effective_gbps\":%.4f,"
      "\"verify_pass\":%s,"
      "\"verify_mode\":\"%s\","
      "\"checked_elements\":%zu,"
      "\"total_elements\":%zu,"
      "\"mismatch_count\":%zu,"
      "\"max_abs_err\":%.6e,"
      "\"max_rel_err\":%.6e,"
      "\"notes\":\"%s\""
      "}\n",
      json_escape(rec.case_id).c_str(), json_escape(rec.suite).c_str(),
      json_escape(rec.tier).c_str(), json_escape(rec.impl).c_str(),
      json_escape(rec.precision).c_str(),
      rec.uses_tensor_core_expected ? "true" : "false",
      json_escape(rec.shape_desc).c_str(), json_escape(rec.denom_type).c_str(),
      static_cast<unsigned long long>(rec.denom_count), rec.flops,
      rec.bytes_moved, json_escape(rec.grid_dim).c_str(),
      json_escape(rec.block_dim).c_str(), json_escape(dev.name).c_str(),
      json_escape(dev.arch.arch_name).c_str(), dev.major, dev.minor,
      dev.total_sms, reported_active_sms, dev.arch.fp32_cores_per_sm,
      dev.arch.int32_cores_per_sm, dev.arch.tensor_cores_per_sm,
      total_fp32_cores, total_int32_cores, total_tensor_cores,
      active_fp32_cores, active_int32_cores, active_tensor_cores,
      static_cast<double>(dev.sm_clock_khz) / 1000.0, rec.timing.min_us,
      rec.timing.median_us, rec.timing.mean_us, rec.timing.p95_us,
      rec.timing.h2d_us, rec.timing.d2h_us, rec.smem_hw_cycles, est_cycles_prop, cyc_per_item_prop,
      gflops, gbps, rec.verify.passed ? "true" : "false",
      json_escape(rec.verify.mode).c_str(), rec.verify.checked_elements,
      rec.verify.total_elements, rec.verify.mismatch_count,
      rec.verify.max_abs_err, rec.verify.max_rel_err,
      json_escape(rec.notes).c_str());
}

#endif  // SWD_GPU_BENCH_CUH
