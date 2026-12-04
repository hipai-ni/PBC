// ============================================================================
// File: app/gpu/aihot_fp32/ah32_kv_page.cu
// Description:
//     CUDA benchmark for AH32 KV Page Intake (INT32 contract matching
//     app/aihot_fp32/ah32_kv_page/ah32_kv_page.c):
//       word[i] = PRMT(in0[i], 0, ctl=0x0123)  (byte reverse)
//       n_valid[i] = POPC(mask[i])
//     Uses native CUDA __byte_perm (PRMT) and __popc (POPC) instructions.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// Verbatim mirror of app/aihot_fp32/ah32_kv_page/ah32_kv_page.c lines 9-35
uint32_t ref_prmt_b32(uint32_t in0, uint32_t in1, uint32_t ctl) {
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    unsigned sel = (ctl >> (i * 4)) & 0xfu;
    uint32_t src = (sel & 4u) ? in1 : in0;
    uint32_t b = (src >> ((sel & 3u) * 8u)) & 0xffu;
    if (sel & 8u) b = (b & 0x80u) ? 0xffu : 0u;
    out |= b << (i * 8);
  }
  return out;
}

int ref_popc_u(uint32_t v) {
  int c = 0;
  for (int i = 0; i < 32; ++i) c += static_cast<int>((v >> i) & 1u);
  return c;
}

__global__ void kv_page_intake_kernel(const uint32_t* __restrict__ words_in,
                                      const uint32_t* __restrict__ masks_in,
                                      uint32_t* __restrict__ words_out,
                                      int* __restrict__ nvalid_out, int n,
                                      uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;

  for (int i = tid; i < n; i += stride) {
    words_out[i] = __byte_perm(words_in[i], 0u, 0x0123u);
    nvalid_out[i] = __popc(masks_in[i]);
  }
}

constexpr int SMEM_N = 2048;
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 128;

__global__ void kv_page_intake_smem_kernel(const uint32_t* __restrict__ words_in,
                                           const uint32_t* __restrict__ masks_in,
                                           uint32_t* __restrict__ words_out,
                                           int* __restrict__ nvalid_out,
                                           int reps,
                                           uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ uint32_t s_win[SMEM_N];
  alignas(16) __shared__ uint32_t s_min[SMEM_N];
  alignas(16) __shared__ uint32_t s_wout[SMEM_N];
  alignas(16) __shared__ int s_nvout[SMEM_N];

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  for (int i = tid; i < SMEM_N; i += bdim) {
    s_win[i] = words_in[i];
    s_min[i] = masks_in[i];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const uint4* __restrict__ win4 = reinterpret_cast<const uint4*>(s_win);
  const uint4* __restrict__ min4 = reinterpret_cast<const uint4*>(s_min);
  uint4* __restrict__ wout4 = reinterpret_cast<uint4*>(s_wout);
  int4* __restrict__ nvout4 = reinterpret_cast<int4*>(s_nvout);
  constexpr int SMEM_N4 = SMEM_N >> 2;

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const uint32_t xorm = static_cast<uint32_t>(reps - 1 - rep);
    for (int i = tid; i < SMEM_N4; i += bdim) {
      uint4 w = win4[i];
      uint4 m = min4[i];
      uint4 wo;
      int4 nvo;
      wo.x = __byte_perm(w.x ^ xorm, 0u, 0x0123u);
      wo.y = __byte_perm(w.y ^ xorm, 0u, 0x0123u);
      wo.z = __byte_perm(w.z ^ xorm, 0u, 0x0123u);
      wo.w = __byte_perm(w.w ^ xorm, 0u, 0x0123u);
      nvo.x = __popc(m.x ^ xorm);
      nvo.y = __popc(m.y ^ xorm);
      nvo.z = __popc(m.z ^ xorm);
      nvo.w = __popc(m.w ^ xorm);
      wout4[i] = wo;
      nvout4[i] = nvo;
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_N; i += bdim) {
    words_out[i] = s_wout[i];
    nvalid_out[i] = s_nvout[i];
  }
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int n_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah32_kv_page\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const size_t bytes = static_cast<size_t>(SMEM_N) * sizeof(uint32_t);
    std::vector<uint32_t> h_words(SMEM_N), h_masks(SMEM_N), h_words_out(SMEM_N, 0);
    std::vector<int> h_nvalid_out(SMEM_N, 0);
    uint32_t rng = 0x01020304u;
    for (int i = 0; i < SMEM_N; ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_words[i] = rng;
      h_masks[i] = rng ^ 0xa5a55a5au;
    }

    uint32_t *d_words = nullptr, *d_masks = nullptr, *d_words_out = nullptr;
    int* d_nvalid_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_words, bytes));
    CUDA_CHECK(cudaMalloc(&d_masks, bytes));
    CUDA_CHECK(cudaMalloc(&d_words_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_nvalid_out, static_cast<size_t>(SMEM_N) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_words, h_words.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_masks, h_masks.data(), bytes, cudaMemcpyHostToDevice));
    });

    const int smem_threads = (cli.block_size > 0) ? cli.block_size : SMEM_THREADS;
    auto launch = [&]() {
      kv_page_intake_smem_kernel<<<1, smem_threads>>>(d_words, d_masks,
                                                      d_words_out, d_nvalid_out,
                                                      SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_words_out.data(), d_words_out, bytes,
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_nvalid_out.data(), d_nvalid_out,
                            static_cast<size_t>(SMEM_N) * sizeof(int),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(SMEM_N) * 2;
    if (cli.verify) {
      vs.mode = "full";
      vs.checked_elements = vs.total_elements;
      for (int i = 0; i < SMEM_N; ++i) {
        if (h_words_out[i] != ref_prmt_b32(h_words[i], 0u, 0x0123u)) {
          ++vs.mismatch_count;
        }
        if (h_nvalid_out[i] != ref_popc_u(h_masks[i])) {
          ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_words));
    CUDA_CHECK(cudaFree(d_masks));
    CUDA_CHECK(cudaFree(d_words_out));
    CUDA_CHECK(cudaFree(d_nvalid_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah32_kv_page";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "N=" + std::to_string(SMEM_N) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(SMEM_N) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 0.0;
    rec.bytes_moved = 4.0 * static_cast<double>(bytes) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(smem_threads);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident __byte_perm(PRMT) + __popc(POPC) (clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int n = 16;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 16;
  } else if (cli.tier == "sm1") {
    n = 262144;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 16777216;
  } else if (cli.tier == "custom") {
    n = 1048576;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_ov > 0) n = n_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<uint32_t> h_words(n), h_masks(n), h_words_out(n, 0);
  std::vector<int> h_nvalid_out(n, 0);
  if (cli.tier == "upu") {
    for (int i = 0; i < n; ++i) {
      h_words[i] = 0x01020304u;
      h_masks[i] = 0x000000a5u;
    }
  } else {
    uint32_t rng = 0x01020304u;
    for (int i = 0; i < n; ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_words[i] = rng;
      h_masks[i] = rng ^ 0xa5a55a5au;
    }
  }

  uint32_t *d_words = nullptr, *d_masks = nullptr, *d_words_out = nullptr;
  int* d_nvalid_out = nullptr;
  const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
  CUDA_CHECK(cudaMalloc(&d_words, bytes));
  CUDA_CHECK(cudaMalloc(&d_masks, bytes));
  CUDA_CHECK(cudaMalloc(&d_words_out, bytes));
  CUDA_CHECK(cudaMalloc(&d_nvalid_out, static_cast<size_t>(n) * sizeof(int)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_words, h_words.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_masks, h_masks.data(), bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (n <= 64) ? 64 : 256;
  int blocks = (n + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    kv_page_intake_kernel<<<blocks, threads>>>(d_words, d_masks, d_words_out,
                                               d_nvalid_out, n, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_words_out.data(), d_words_out, bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nvalid_out.data(), d_nvalid_out,
                          static_cast<size_t>(n) * sizeof(int),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(n) * 2;
  if (cli.verify) {
    const int check_n = (n <= 262144) ? n : 65536;
    vs.mode = (check_n == n) ? "full" : "prefix_64k";
    vs.checked_elements = static_cast<size_t>(check_n) * 2;
    for (int i = 0; i < check_n; ++i) {
      if (h_words_out[i] != ref_prmt_b32(h_words[i], 0u, 0x0123u)) {
        ++vs.mismatch_count;
      }
      if (h_nvalid_out[i] != ref_popc_u(h_masks[i])) {
        ++vs.mismatch_count;
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_words));
  CUDA_CHECK(cudaFree(d_masks));
  CUDA_CHECK(cudaFree(d_words_out));
  CUDA_CHECK(cudaFree(d_nvalid_out));

  BenchRecord rec;
  rec.case_id = "ah32_kv_page";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "N=" + std::to_string(n);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(n);
  rec.flops = 0.0;
  rec.bytes_moved = 4.0 * static_cast<double>(bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "native __byte_perm(PRMT) + __popc(POPC) matching ah32_kv_page.c (INT32 CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
