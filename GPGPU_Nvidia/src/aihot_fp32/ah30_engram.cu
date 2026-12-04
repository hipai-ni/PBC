// ============================================================================
// File: app/gpu/aihot_fp32/ah30_engram.cu
// Description:
//     CUDA benchmark for AH30 Engram Gated Memory Lookup (INT32 contract
//     matching app/aihot_fp32/ah30_engram/ah30_engram.c):
//       hid = hash_id % vocab; z = (e*h) >> sqrt_shift(d);
//       gate = sigmoid_q(z); out = ((gate * e) >> 16) + h.
//     Links directly against ah30_engram.c (-Dmain=aihot_orig_main).
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void engram_i(const int32_t* hash_ids, const int32_t* emb,
              const int32_t* hidden, int32_t* out, int b, int l, int vocab,
              int d);
}

namespace {

__device__ __forceinline__ int32_t w_shift_dev(int32_t gap) {
  if (gap <= 0) return static_cast<int32_t>(1u << 16);
  if (gap >= 16) return 0;
  return static_cast<int32_t>((1u << 16) >> gap);
}

__device__ __forceinline__ int norm_shift_dev(int32_t sum) {
  if (sum <= 1) return 0;
  int s = 31 - __clz(static_cast<uint32_t>(sum));
  return (s <= 16) ? 0 : (s - 16);
}

__device__ __forceinline__ int32_t sigmoid_q_dev(int32_t z) {
  int32_t mx = (z > 0) ? z : 0;
  int32_t w0 = w_shift_dev(mx - z);
  int32_t w1 = w_shift_dev(mx);
  int sh = norm_shift_dev(w0 + w1);
  return w0 >> sh;
}

__global__ void engram_i_kernel(const int32_t* __restrict__ hash_ids,
                                const int32_t* __restrict__ emb,
                                const int32_t* __restrict__ hidden,
                                int32_t* __restrict__ out, int total_tokens,
                                uint32_t vocab, int d, int zsh,
                                uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  const bool pow2_vocab = (vocab != 0u && (vocab & (vocab - 1u)) == 0u);
  const uint32_t mask = vocab - 1u;

  for (int tok = blockIdx.x; tok < total_tokens; tok += gridDim.x) {
    uint32_t raw_id = static_cast<uint32_t>(hash_ids[tok]);
    uint32_t hid = pow2_vocab ? (raw_id & mask) : (raw_id % vocab);
    const int32_t* emb_row = emb + static_cast<size_t>(hid) * d;
    const int32_t* h_row = hidden + static_cast<size_t>(tok) * d;
    int32_t* o_row = out + static_cast<size_t>(tok) * d;

    for (int di = threadIdx.x; di < d; di += blockDim.x) {
      int32_t e = emb_row[di];
      int32_t h = h_row[di];
      int32_t z = static_cast<int32_t>((static_cast<int64_t>(e) * h) >> zsh);
      int32_t gate = sigmoid_q_dev(z);
      o_row[di] = static_cast<int32_t>((static_cast<int64_t>(gate) * e) >> 16) + h;
    }
  }
}

constexpr int SMEM_TOK = 32;
constexpr int SMEM_VOCAB = 32;
constexpr int SMEM_D = 64;
constexpr int SMEM_TOTAL = SMEM_TOK * SMEM_D;  // 2048 int32 = 8 KB
constexpr int SMEM_THREADS = 512;
constexpr int SMEM_REPS = 128;

__global__ void engram_i_smem_kernel(const int32_t* __restrict__ hash_ids,
                                     const int32_t* __restrict__ emb,
                                     const int32_t* __restrict__ hidden,
                                     int32_t* __restrict__ out, int zsh,
                                     int reps, uint64_t* __restrict__ d_cyc) {
  alignas(16) __shared__ int32_t s_hash[SMEM_TOK];
  alignas(16) __shared__ int32_t s_emb[SMEM_VOCAB * SMEM_D];
  alignas(16) __shared__ int32_t s_hid[SMEM_TOTAL];
  alignas(16) __shared__ int32_t s_out[SMEM_TOTAL];

  const int tid = threadIdx.x;
  if (tid < SMEM_TOK) s_hash[tid] = hash_ids[tid];
  for (int i = tid; i < SMEM_VOCAB * SMEM_D; i += SMEM_THREADS) s_emb[i] = emb[i];
  for (int i = tid; i < SMEM_TOTAL; i += SMEM_THREADS) s_hid[i] = hidden[i];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

  const int4* __restrict__ s_emb4 = reinterpret_cast<const int4*>(s_emb);
  const int4* __restrict__ s_hid4 = reinterpret_cast<const int4*>(s_hid);
  int4* __restrict__ s_out4 = reinterpret_cast<int4*>(s_out);
  constexpr int TOTAL4 = SMEM_TOTAL >> 2;  // 512 int4 = 1 per thread

#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const int32_t bias = reps - 1 - rep;
    const int tok = tid >> 4;   // 64 ints = 16 int4 per token
    const int di4 = tid & 15;
    const uint32_t hid = static_cast<uint32_t>(s_hash[tok]) & (SMEM_VOCAB - 1u);
    int4 ev = s_emb4[(hid << 4) + di4];
    int4 hv = s_hid4[tid];
    int4 ov;
    auto calc = [&](int32_t e, int32_t h0) -> int32_t {
      int32_t h = h0 + bias;
      int32_t z = static_cast<int32_t>((static_cast<int64_t>(e) * h) >> zsh);
      int32_t gate = sigmoid_q_dev(z);
      return static_cast<int32_t>((static_cast<int64_t>(gate) * e) >> 16) + h;
    };
    ov.x = calc(ev.x, hv.x);
    ov.y = calc(ev.y, hv.y);
    ov.z = calc(ev.z, hv.z);
    ov.w = calc(ev.w, hv.w);
    s_out4[tid] = ov;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int i = tid; i < SMEM_TOTAL; i += SMEM_THREADS) out[i] = s_out[i];
}

int host_sqrt_shift(int d) {
  if (d <= 1) return 0;
  uint32_t v = static_cast<uint32_t>(d);
  int s = 0;
  while (v > 1u) {
    v >>= 1;
    ++s;
  }
  return s >> 1;
}

}  // namespace

int main(int argc, char** argv) {
  CommonCli cli;
  int b_ov = -1, l_ov = -1, d_ov = -1, vocab_ov = -1;
  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--b" && i + 1 < argc) {
      b_ov = std::atoi(argv[++i]);
    } else if (arg == "--l" && i + 1 < argc) {
      l_ov = std::atoi(argv[++i]);
    } else if (arg == "--d" && i + 1 < argc) {
      d_ov = std::atoi(argv[++i]);
    } else if (arg == "--vocab" && i + 1 < argc) {
      vocab_ov = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }
  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for ah30_engram\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int total_tokens = SMEM_TOK;
    const size_t total = SMEM_TOTAL;
    const size_t emb_elems = static_cast<size_t>(SMEM_VOCAB) * SMEM_D;
    std::vector<int32_t> h_hash(total_tokens), h_emb(emb_elems), h_hid(total),
        h_out(total, 0);
    uint32_t rng = 0x55aa1234u;
    for (int i = 0; i < total_tokens; ++i) {
      rng = rng * 1664525u + 1013904223u;
      h_hash[i] = static_cast<int32_t>(rng & 0x7fffffffu);
    }
    for (size_t i = 0; i < emb_elems; ++i) {
      h_emb[i] = static_cast<int32_t>((i % 19) - 9);
    }
    for (size_t i = 0; i < total; ++i) {
      h_hid[i] = static_cast<int32_t>((i % 13) - 6);
    }

    int32_t *d_hash = nullptr, *d_emb = nullptr, *d_hid = nullptr, *d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hash, static_cast<size_t>(total_tokens) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_emb, emb_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hid, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_hash, h_hash.data(),
                            static_cast<size_t>(total_tokens) * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), emb_elems * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_hid, h_hid.data(), total * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    });

    const int zsh = host_sqrt_shift(SMEM_D);
    auto launch = [&]() {
      engram_i_smem_kernel<<<1, SMEM_THREADS>>>(d_hash, d_emb, d_hid, d_out,
                                                zsh, SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total;
    if (cli.verify) {
      std::vector<int32_t> h_ref(total, 0);
      engram_i(h_hash.data(), h_emb.data(), h_hid.data(), h_ref.data(), 1,
               SMEM_TOK, SMEM_VOCAB, SMEM_D);
      vs.mode = "full";
      vs.checked_elements = total;
      for (size_t i = 0; i < total; ++i) {
        if (h_out[i] != h_ref[i]) ++vs.mismatch_count;
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_hash));
    CUDA_CHECK(cudaFree(d_emb));
    CUDA_CHECK(cudaFree(d_hid));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "ah30_engram";
    rec.suite = "aihot_fp32";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "L=" + std::to_string(SMEM_TOK) + ",D=" + std::to_string(SMEM_D) +
                     ",V=" + std::to_string(SMEM_VOCAB) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "output";
    rec.denom_count = static_cast<uint64_t>(total) * static_cast<uint64_t>(SMEM_REPS);
    rec.flops = 0.0;
    rec.bytes_moved = (3.0 * static_cast<double>(total) +
                       static_cast<double>(total_tokens)) *
                      sizeof(int32_t) * static_cast<double>(SMEM_REPS);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident INT32 Engram hash lookup + gated residual (clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int b = 1, l = 3, vocab = 4, d = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    b = 1;
    l = 3;
    vocab = 4;
    d = 1;
  } else if (cli.tier == "sm1") {
    b = 16;
    l = 64;
    vocab = 1024;
    d = 256;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    b = 32;
    l = 512;
    vocab = 4096;
    d = 1024;
  } else if (cli.tier == "custom") {
    b = 8;
    l = 256;
    vocab = 2048;
    d = 512;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (b_ov > 0) b = b_ov;
  if (l_ov > 0) l = l_ov;
  if (d_ov > 0) d = d_ov;
  if (vocab_ov > 0) vocab = vocab_ov;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int total_tokens = b * l;
  const size_t total = static_cast<size_t>(total_tokens) * d;
  const size_t emb_elems = static_cast<size_t>(vocab) * d;
  std::vector<int32_t> h_hash(total_tokens), h_emb(emb_elems), h_hid(total),
      h_out(total, 0);

  uint32_t rng = 0x55aa1234u;
  for (int i = 0; i < total_tokens; ++i) {
    rng = rng * 1664525u + 1013904223u;
    h_hash[i] = static_cast<int32_t>(rng & 0x7fffffffu);
  }
  for (size_t i = 0; i < emb_elems; ++i) {
    h_emb[i] = static_cast<int32_t>((i % 19) - 9);
  }
  for (size_t i = 0; i < total; ++i) {
    h_hid[i] = static_cast<int32_t>((i % 13) - 6);
  }

  int32_t *d_hash = nullptr, *d_emb = nullptr, *d_hid = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hash, static_cast<size_t>(total_tokens) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_emb, emb_elems * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_hid, total * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(int32_t)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_hash, h_hash.data(),
                          static_cast<size_t>(total_tokens) * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), emb_elems * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hid, h_hid.data(), total * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  });

  const int zsh = host_sqrt_shift(d);
  int threads = (d <= 32) ? 32 : ((d <= 128) ? 128 : 256);
  int blocks = total_tokens;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    engram_i_kernel<<<blocks, threads>>>(d_hash, d_emb, d_hid, d_out,
                                         total_tokens, static_cast<uint32_t>(vocab),
                                         d, zsh, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total;
  if (cli.verify) {
    const int check_b = (total <= 1048576ULL) ? b : 2;
    std::vector<int32_t> h_ref(static_cast<size_t>(check_b) * l * d, 0);
    engram_i(h_hash.data(), h_emb.data(), h_hid.data(), h_ref.data(), check_b,
             l, vocab, d);
    vs.mode = (check_b == b) ? "full" : "prefix_2b";
    vs.checked_elements = h_ref.size();
    for (size_t i = 0; i < h_ref.size(); ++i) {
      if (h_out[i] != h_ref[i]) ++vs.mismatch_count;
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_hash));
  CUDA_CHECK(cudaFree(d_emb));
  CUDA_CHECK(cudaFree(d_hid));
  CUDA_CHECK(cudaFree(d_out));

  BenchRecord rec;
  rec.case_id = "ah30_engram";
  rec.suite = "aihot_fp32";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(b) + ",L=" + std::to_string(l) +
                   ",D=" + std::to_string(d) + ",V=" + std::to_string(vocab);
  rec.denom_type = "output";
  rec.denom_count = static_cast<uint64_t>(total);
  rec.flops = 0.0;
  rec.bytes_moved = (3.0 * static_cast<double>(total) +
                     static_cast<double>(total_tokens)) *
                    sizeof(int32_t);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "INT32 hash lookup + shift-sigmoid gated residual matching ah30_engram.c (INT32 CUDA Core)";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
