// ============================================================================
// File: backends/gpu_nv/case_world/cw33_huff_dec.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 33: Huffman Decoder (uint8).
//     Links directly against app/case_world/33_Huffman_decode/33_Huffman_decode.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct HuffNode {
  int32_t sym;
  int32_t freq;
  int32_t left;
  int32_t right;
};

extern "C" {
int32_t Huffman_decode(const uint8_t* bitbuf, int32_t nbits,
                       const HuffNode* nodes, int32_t root,
                       uint8_t* out, int32_t out_cap);
}

__global__ void cw33_huff_dec_kernel(const uint8_t* __restrict__ bitbuf_all,
                                     const int32_t* __restrict__ nbits_all,
                                     const HuffNode* __restrict__ nodes,
                                     int32_t root,
                                     uint8_t* __restrict__ out_all,
                                     int32_t* __restrict__ out_cnt,
                                     int batch, int32_t bitbuf_stride,
                                     int32_t out_cap, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int b = tid; b < batch; b += stride) {
    const uint8_t* bitbuf = bitbuf_all + static_cast<size_t>(b) * bitbuf_stride;
    int32_t nbits = nbits_all[b];
    uint8_t* out = out_all + static_cast<size_t>(b) * out_cap;

    if (nbits < 0 || root < 0 || out_cap <= 0) {
      out_cnt[b] = (nbits == 0) ? 0 : -1;
      continue;
    }

    int32_t bitpos = 0;
    int32_t o = 0;
    int32_t err = 0;
    while (bitpos < nbits && o < out_cap) {
      int32_t idx = root;
      if (nodes[idx].left < 0 && nodes[idx].right < 0) {
        bitpos++;
      } else {
        while (nodes[idx].left >= 0 || nodes[idx].right >= 0) {
          if (bitpos >= nbits) {
            err = 1;
            break;
          }
          int32_t byte_i = bitpos / 8;
          int32_t bit_off = 7 - (bitpos % 8);
          int32_t bitv = (bitbuf[byte_i] >> bit_off) & 1;
          bitpos++;
          idx = bitv ? nodes[idx].right : nodes[idx].left;
        }
        if (err) break;
      }
      out[o++] = static_cast<uint8_t>(nodes[idx].sym);
    }
    out_cnt[b] = err ? -1 : o;
  }
}

static constexpr int CW33_SMEM_THREADS = 256;
static constexpr int CW33_SMEM_BATCH = 256;
static constexpr int CW33_SMEM_N = 64;
static constexpr int CW33_SMEM_BITBUF_STRIDE = CW33_SMEM_N + 16;
static constexpr int CW33_SMEM_MAX_NODES = 32;
static constexpr int CW33_SMEM_REPS = 64;

__global__ void cw33_huff_dec_smem_kernel(const uint8_t* __restrict__ bitbuf_all,
                                          const int32_t* __restrict__ nbits_all,
                                          const HuffNode* __restrict__ nodes,
                                          int32_t num_nodes, int32_t root,
                                          uint8_t* __restrict__ out_all,
                                          int32_t* __restrict__ out_cnt,
                                          uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] for zero bank conflicts:
  // 80*256 (20KB) + 64*256 (16KB) + 256*4*2 (2KB) + 32*16 (0.5KB) = 38.5KB <= 48KB
  __shared__ uint8_t s_bitbuf[CW33_SMEM_BITBUF_STRIDE][CW33_SMEM_BATCH];
  __shared__ uint8_t s_out[CW33_SMEM_N][CW33_SMEM_BATCH];
  __shared__ int32_t s_nbits[CW33_SMEM_BATCH];
  __shared__ int32_t s_out_cnt[CW33_SMEM_BATCH];
  __shared__ HuffNode s_nodes[CW33_SMEM_MAX_NODES];

  const int tid = threadIdx.x;
  if (tid < num_nodes && tid < CW33_SMEM_MAX_NODES) {
    s_nodes[tid] = nodes[tid];
  }
  const uint8_t* g_bitbuf =
      bitbuf_all + static_cast<size_t>(tid) * CW33_SMEM_BITBUF_STRIDE;
  for (int i = 0; i < CW33_SMEM_BITBUF_STRIDE; ++i) {
    s_bitbuf[i][tid] = g_bitbuf[i];
  }
  s_nbits[tid] = nbits_all[tid];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW33_SMEM_REPS; ++rep) {
    uint8_t xor_out = static_cast<uint8_t>(CW33_SMEM_REPS - 1 - rep);
    int32_t nbits = s_nbits[tid];
    int32_t bitpos = 0;
    int32_t o = 0;
    int32_t err = 0;
    int32_t cur_byte_i = -1;
    uint8_t cur_byte = 0u;
    while (bitpos < nbits && o < CW33_SMEM_N) {
      int32_t idx = root;
      int32_t lch = s_nodes[idx].left;
      int32_t rch = s_nodes[idx].right;
      if (lch < 0 && rch < 0) {
        bitpos++;
      } else {
        while (lch >= 0 || rch >= 0) {
          if (bitpos >= nbits) {
            err = 1;
            break;
          }
          int32_t byte_i = bitpos >> 3;
          if (byte_i != cur_byte_i) {
            cur_byte = s_bitbuf[byte_i][tid];
            cur_byte_i = byte_i;
          }
          int32_t bit_off = 7 - (bitpos & 7);
          int32_t bitv = (cur_byte >> bit_off) & 1;
          bitpos++;
          idx = bitv ? rch : lch;
          lch = s_nodes[idx].left;
          rch = s_nodes[idx].right;
        }
        if (err) break;
      }
      s_out[o][tid] = static_cast<uint8_t>(s_nodes[idx].sym) ^ xor_out;
      ++o;
    }
    s_out_cnt[tid] = err ? -1 : o;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  uint8_t* g_out = out_all + static_cast<size_t>(tid) * CW33_SMEM_N;
  for (int i = 0; i < CW33_SMEM_N; ++i) {
    g_out[i] = s_out[i][tid];
  }
  out_cnt[tid] = s_out_cnt[tid];
}

static void build_host_code_table(const HuffNode* nodes, int32_t idx,
                                  uint32_t code, int32_t len,
                                  uint32_t* codes, int32_t* clen) {
  if (nodes[idx].left < 0 && nodes[idx].right < 0) {
    if (nodes[idx].sym >= 0) {
      codes[nodes[idx].sym] = code;
      clen[nodes[idx].sym] = (len != 0) ? len : 1;
    }
    return;
  }
  if (nodes[idx].left >= 0) {
    build_host_code_table(nodes, nodes[idx].left, code << 1, len + 1, codes, clen);
  }
  if (nodes[idx].right >= 0) {
    build_host_code_table(nodes, nodes[idx].right, (code << 1) | 1u, len + 1, codes, clen);
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int batch_override = -1;
  int n_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw33_huff_dec (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW33_SMEM_BATCH;
    constexpr int32_t n = CW33_SMEM_N;
    constexpr int32_t bitbuf_stride = CW33_SMEM_BITBUF_STRIDE;
    constexpr int32_t out_cap = CW33_SMEM_N;
    constexpr size_t total_symbols = static_cast<size_t>(batch) * static_cast<size_t>(n);
    constexpr size_t total_bitbuf =
        static_cast<size_t>(batch) * static_cast<size_t>(bitbuf_stride);

    std::vector<HuffNode> h_nodes = {
        {'A', 128, -1, -1},  // 0
        {'B',  64, -1, -1},  // 1
        {'C',  32, -1, -1},  // 2
        {'D',  16, -1, -1},  // 3
        {'E',   8, -1, -1},  // 4
        {'F',   4, -1, -1},  // 5
        {'G',   2, -1, -1},  // 6
        {'H',   1, -1, -1},  // 7
        {-1,    3,  6,  7},  // 8
        {-1,    7,  5,  8},  // 9
        {-1,   15,  4,  9},  // 10
        {-1,   31,  3, 10},  // 11
        {-1,   63,  2, 11},  // 12
        {-1,  127,  1, 12},  // 13
        {-1,  255,  0, 13},  // 14 (root)
    };
    const int32_t root = 14;

    uint32_t codes[256] = {};
    int32_t clen[256] = {};
    build_host_code_table(h_nodes.data(), root, 0u, 0, codes, clen);

    std::vector<uint8_t> h_bitbuf(total_bitbuf, 0u);
    std::vector<int32_t> h_nbits(batch, 0);
    std::vector<uint8_t> h_out(total_symbols, 0u);
    std::vector<int32_t> h_out_cnt(batch, 0);

    for (int b = 0; b < batch; ++b) {
      uint8_t* dst = h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_stride;
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x12345678u;
      int32_t bitpos = 0;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        uint32_t r = (st >> 16) & 0xFFu;
        uint8_t sym = 'A';
        if (r < 128u) sym = 'A';
        else if (r < 192u) sym = 'B';
        else if (r < 224u) sym = 'C';
        else if (r < 240u) sym = 'D';
        else if (r < 248u) sym = 'E';
        else if (r < 252u) sym = 'F';
        else if (r < 254u) sym = 'G';
        else sym = 'H';
        int32_t L = clen[sym];
        uint32_t c = codes[sym];
        for (int32_t k = L - 1; k >= 0; --k) {
          if ((c >> k) & 1u) {
            dst[bitpos / 8] |= static_cast<uint8_t>(1u << (7 - (bitpos % 8)));
          }
          bitpos++;
        }
      }
      h_nbits[b] = bitpos;
    }

    uint8_t *d_bitbuf = nullptr, *d_out = nullptr;
    int32_t *d_nbits = nullptr, *d_out_cnt = nullptr;
    HuffNode* d_nodes = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bitbuf, total_bitbuf * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_nbits, static_cast<size_t>(batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(HuffNode)));
    CUDA_CHECK(cudaMalloc(&d_out, total_symbols * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_out_cnt, static_cast<size_t>(batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_bitbuf, h_bitbuf.data(), total_bitbuf * sizeof(uint8_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nbits, h_nbits.data(), static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(HuffNode),
                            cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw33_huff_dec_smem_kernel<<<1, CW33_SMEM_THREADS>>>(
          d_bitbuf, d_nbits, d_nodes, static_cast<int32_t>(h_nodes.size()), root,
          d_out, d_out_cnt, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    for (int i = 0; i < cli.warmup; ++i) launch_smem();
    CUDA_CHECK(cudaDeviceSynchronize());

    const int runs = (cli.iters > 0) ? cli.iters : 1;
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
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_samples.push_back(static_cast<double>(h_cyc));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::sort(us_samples.begin(), us_samples.end());
    std::sort(cyc_samples.begin(), cyc_samples.end());
    auto calc_median = [](const std::vector<double>& v) -> double {
      size_t mid = v.size() / 2;
      return (v.size() % 2 == 1) ? v[mid] : (0.5 * (v[mid - 1] + v[mid]));
    };

    double sum_us = 0.0;
    for (double v : us_samples) sum_us += v;
    TimingStats timing;
    timing.min_us = us_samples.front();
    timing.mean_us = sum_us / static_cast<double>(us_samples.size());
    timing.median_us = calc_median(us_samples);
    size_t p95_idx = static_cast<size_t>(std::ceil(0.95 * us_samples.size())) - 1;
    if (p95_idx >= us_samples.size()) p95_idx = us_samples.size() - 1;
    timing.p95_us = us_samples[p95_idx];
    timing.h2d_us = h2d_us;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_symbols * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out_cnt.data(), d_out_cnt,
                            static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_symbols;
    if (cli.verify) {
      std::vector<uint8_t> ref_out(out_cap, 0u);
      vs.mode = "full";
      vs.checked_elements = total_symbols;
      for (int b = 0; b < batch; ++b) {
        int32_t ref_cnt = Huffman_decode(
            h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_stride, h_nbits[b],
            h_nodes.data(), root, ref_out.data(), out_cap);
        if (h_out_cnt[b] != ref_cnt) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
          continue;
        }
        const uint8_t* got = h_out.data() + static_cast<size_t>(b) * out_cap;
        for (int32_t i = 0; i < ref_cnt; ++i) {
          if (got[i] != ref_out[i]) {
            ++vs.mismatch_count;
            double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_out[i]));
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_bitbuf));
    CUDA_CHECK(cudaFree(d_nbits));
    CUDA_CHECK(cudaFree(d_nodes));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_cnt));
    CUDA_CHECK(cudaFree(d_cyc));

    double total_in_bytes = 0.0;
    for (int b = 0; b < batch; ++b) {
      total_in_bytes += static_cast<double>((h_nbits[b] + 7) / 8);
    }

    BenchRecord rec;
    rec.case_id = "cw33_huff_dec";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint8";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",reps=" + std::to_string(CW33_SMEM_REPS);
    rec.denom_type = "symbol";
    rec.denom_count = static_cast<uint64_t>(CW33_SMEM_REPS) *
                      static_cast<uint64_t>(total_symbols);
    rec.flops = 0.0;
    rec.bytes_moved = static_cast<double>(CW33_SMEM_REPS) *
                      (total_in_bytes + static_cast<double>(total_symbols));
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW33_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 38.5KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int32_t n = 6;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 6;
  } else if (cli.tier == "sm1") {
    batch = 256;
    n = 128;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 32768;
    n = 128;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 4096;
    n = (n_override > 0) ? n_override : 128;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<HuffNode> h_nodes;
  int32_t root = 0;
  if (cli.tier == "upu" && batch == 1 && n == 6) {
    // Exact selftest tree from 33_Huffman_decode.c: 'A'->0, 'B'->10, 'C'->11
    h_nodes = {
        {'A', 5, -1, -1},
        {'B', 2, -1, -1},
        {'C', 1, -1, -1},
        {-1,  3,  1,  2},
        {-1,  8,  0,  3},
    };
    root = 4;
  } else {
    // 8-symbol skewed Huffman tree (15 nodes) over 'A'..'H'.
    // Depths: A:1, B:2, C:3, D:4, E:5, F:6, G:7, H:7
    h_nodes = {
        {'A', 128, -1, -1},  // 0
        {'B',  64, -1, -1},  // 1
        {'C',  32, -1, -1},  // 2
        {'D',  16, -1, -1},  // 3
        {'E',   8, -1, -1},  // 4
        {'F',   4, -1, -1},  // 5
        {'G',   2, -1, -1},  // 6
        {'H',   1, -1, -1},  // 7
        {-1,    3,  6,  7},  // 8
        {-1,    7,  5,  8},  // 9
        {-1,   15,  4,  9},  // 10
        {-1,   31,  3, 10},  // 11
        {-1,   63,  2, 11},  // 12
        {-1,  127,  1, 12},  // 13
        {-1,  255,  0, 13},  // 14 (root)
    };
    root = 14;
  }

  uint32_t codes[256] = {};
  int32_t clen[256] = {};
  build_host_code_table(h_nodes.data(), root, 0u, 0, codes, clen);

  const int32_t bitbuf_stride = n + 16;
  const int32_t out_cap = n;
  const size_t total_symbols = static_cast<size_t>(batch) * static_cast<size_t>(n);
  const size_t total_bitbuf = static_cast<size_t>(batch) * static_cast<size_t>(bitbuf_stride);

  std::vector<uint8_t> h_bitbuf(total_bitbuf, 0u);
  std::vector<int32_t> h_nbits(batch, 0);
  std::vector<uint8_t> h_out(total_symbols, 0u);
  std::vector<int32_t> h_out_cnt(batch, 0);

  if (cli.tier == "upu" && batch == 1 && n == 6) {
    h_bitbuf[0] = 0x59u;
    h_bitbuf[1] = 0x00u;
    h_nbits[0] = 9;
  } else {
    for (int b = 0; b < batch; ++b) {
      uint8_t* dst = h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_stride;
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x12345678u;
      int32_t bitpos = 0;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        uint32_t r = (st >> 16) & 0xFFu;
        uint8_t sym = 'A';
        if (r < 128u) sym = 'A';
        else if (r < 192u) sym = 'B';
        else if (r < 224u) sym = 'C';
        else if (r < 240u) sym = 'D';
        else if (r < 248u) sym = 'E';
        else if (r < 252u) sym = 'F';
        else if (r < 254u) sym = 'G';
        else sym = 'H';
        int32_t L = clen[sym];
        uint32_t c = codes[sym];
        for (int32_t k = L - 1; k >= 0; --k) {
          if ((c >> k) & 1u) {
            dst[bitpos / 8] |= static_cast<uint8_t>(1u << (7 - (bitpos % 8)));
          }
          bitpos++;
        }
      }
      h_nbits[b] = bitpos;
    }
  }

  uint8_t *d_bitbuf = nullptr, *d_out = nullptr;
  int32_t *d_nbits = nullptr, *d_out_cnt = nullptr;
  HuffNode* d_nodes = nullptr;

  CUDA_CHECK(cudaMalloc(&d_bitbuf, total_bitbuf * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_nbits, static_cast<size_t>(batch) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(HuffNode)));
  CUDA_CHECK(cudaMalloc(&d_out, total_symbols * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_out_cnt, static_cast<size_t>(batch) * sizeof(int32_t)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_bitbuf, h_bitbuf.data(), total_bitbuf * sizeof(uint8_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nbits, h_nbits.data(), static_cast<size_t>(batch) * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(HuffNode),
                          cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw33_huff_dec_kernel<<<blocks, threads>>>(d_bitbuf, d_nbits, d_nodes, root,
                                              d_out, d_out_cnt, batch,
                                              bitbuf_stride, out_cap, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total_symbols * sizeof(uint8_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_cnt.data(), d_out_cnt,
                          static_cast<size_t>(batch) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_symbols;
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    std::vector<uint8_t> ref_out(out_cap, 0u);
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * static_cast<size_t>(n);

    for (int b = 0; b < verify_batch; ++b) {
      int32_t ref_cnt = Huffman_decode(
          h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_stride, h_nbits[b],
          h_nodes.data(), root, ref_out.data(), out_cap);
      if (h_out_cnt[b] != ref_cnt) {
        ++vs.mismatch_count;
        vs.max_abs_err = 1.0;
        continue;
      }
      const uint8_t* got = h_out.data() + static_cast<size_t>(b) * out_cap;
      for (int32_t i = 0; i < ref_cnt; ++i) {
        if (got[i] != ref_out[i]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_out[i]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_bitbuf));
  CUDA_CHECK(cudaFree(d_nbits));
  CUDA_CHECK(cudaFree(d_nodes));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_out_cnt));

  double total_in_bytes = 0.0;
  for (int b = 0; b < batch; ++b) {
    total_in_bytes += static_cast<double>((h_nbits[b] + 7) / 8);
  }

  BenchRecord rec;
  rec.case_id = "cw33_huff_dec";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint8";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "symbol";
  rec.denom_count = static_cast<uint64_t>(total_symbols);
  rec.flops = 0.0;
  rec.bytes_moved = total_in_bytes + static_cast<double>(total_symbols);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched integer Huffman bitstream decoder (1 thread/stream); CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
