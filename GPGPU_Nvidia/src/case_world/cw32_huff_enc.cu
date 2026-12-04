// ============================================================================
// File: backends/gpu_nv/case_world/cw32_huff_enc.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 32: Huffman Encoder (uint8).
//     Links directly against app/case_world/32_Huffman_encode/32_Huffman_encode.c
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
int32_t Huffman_encode(const uint8_t* in, int32_t n, uint8_t* bitbuf,
                       int32_t bitbuf_cap, uint32_t* codes, int32_t* clen,
                       int32_t* nbits_out, HuffNode* nodes_out,
                       int32_t* nnodes_out);
}

struct HuffEncScratch {
  int32_t freq[256];
  HuffNode nodes[512];
  int32_t active[256];
  uint32_t codes[256];
  int32_t clen[256];
  int32_t st_idx[256];
  uint32_t st_code[256];
  int32_t st_len[256];
};

__global__ void cw32_huff_enc_kernel(const uint8_t* __restrict__ in_all,
                                     uint8_t* __restrict__ bitbuf_all,
                                     int32_t* __restrict__ nbits_out,
                                     int32_t* __restrict__ root_out,
                                     HuffEncScratch* __restrict__ scratch_all,
                                     int batch, int32_t n, int32_t bitbuf_cap,
                                     uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  HuffEncScratch* sc = scratch_all + tid;

  for (int b = tid; b < batch; b += stride) {
    const uint8_t* in = in_all + static_cast<size_t>(b) * n;
    uint8_t* bitbuf = bitbuf_all + static_cast<size_t>(b) * bitbuf_cap;

    int32_t* freq = sc->freq;
    HuffNode* nodes = sc->nodes;
    int32_t* active = sc->active;
    uint32_t* codes = sc->codes;
    int32_t* clen = sc->clen;

    for (int32_t i = 0; i < 256; ++i) freq[i] = 0;
    for (int32_t i = 0; i < n; ++i) {
      freq[in[i]]++;
    }

    int32_t nn = 0;
    int32_t an = 0;
    for (int32_t i = 0; i < 256; ++i) {
      if (freq[i] > 0) {
        nodes[nn].sym = i;
        nodes[nn].freq = freq[i];
        nodes[nn].left = -1;
        nodes[nn].right = -1;
        active[an++] = nn++;
      }
    }

    if (an == 0) {
      nbits_out[b] = 0;
      root_out[b] = 0;
      continue;
    }

    while (an > 1) {
      int32_t ia = 0;
      for (int32_t i = 1; i < an; ++i) {
        if (nodes[active[i]].freq < nodes[active[ia]].freq) ia = i;
      }
      int32_t t = active[0];
      active[0] = active[ia];
      active[ia] = t;

      int32_t ib = 1;
      for (int32_t i = 2; i < an; ++i) {
        if (nodes[active[i]].freq < nodes[active[ib]].freq) ib = i;
      }
      t = active[1];
      active[1] = active[ib];
      active[ib] = t;

      int32_t a = active[0];
      int32_t bnode = active[1];
      nodes[nn].sym = -1;
      nodes[nn].freq = nodes[a].freq + nodes[bnode].freq;
      nodes[nn].left = a;
      nodes[nn].right = bnode;
      active[0] = nn++;
      active[1] = active[an - 1];
      an--;
    }
    int32_t root = active[0];

    for (int32_t i = 0; i < 256; ++i) {
      codes[i] = 0u;
      clen[i] = 0;
    }

    // Iterative DFS matching recursive huff_build_codes exactly.
    int32_t sp = 0;
    sc->st_idx[sp] = root;
    sc->st_code[sp] = 0u;
    sc->st_len[sp] = 0;
    sp++;
    while (sp > 0) {
      --sp;
      int32_t idx = sc->st_idx[sp];
      uint32_t code = sc->st_code[sp];
      int32_t len = sc->st_len[sp];
      if (nodes[idx].left < 0 && nodes[idx].right < 0) {
        if (nodes[idx].sym >= 0) {
          codes[nodes[idx].sym] = code;
          clen[nodes[idx].sym] = (len != 0) ? len : 1;
        }
      } else {
        if (nodes[idx].right >= 0) {
          sc->st_idx[sp] = nodes[idx].right;
          sc->st_code[sp] = (code << 1) | 1u;
          sc->st_len[sp] = len + 1;
          sp++;
        }
        if (nodes[idx].left >= 0) {
          sc->st_idx[sp] = nodes[idx].left;
          sc->st_code[sp] = code << 1;
          sc->st_len[sp] = len + 1;
          sp++;
        }
      }
    }

    for (int32_t i = 0; i < bitbuf_cap; ++i) bitbuf[i] = 0u;

    int32_t bitpos = 0;
    int32_t overflow = 0;
    for (int32_t i = 0; i < n && !overflow; ++i) {
      uint8_t s = in[i];
      int32_t L = clen[s];
      uint32_t c = codes[s];
      for (int32_t bit_i = L - 1; bit_i >= 0; --bit_i) {
        int32_t byte_i = bitpos / 8;
        int32_t bit_off = 7 - (bitpos % 8);
        if (byte_i >= bitbuf_cap) {
          overflow = 1;
          break;
        }
        if ((c >> bit_i) & 1u) {
          bitbuf[byte_i] |= static_cast<uint8_t>(1u << bit_off);
        }
        bitpos++;
      }
    }

    if (overflow) {
      nbits_out[b] = -1;
      root_out[b] = -1;
    } else {
      nbits_out[b] = bitpos;
      root_out[b] = root;
    }
  }
}

static constexpr int CW32_SMEM_THREADS = 256;
static constexpr int CW32_SMEM_BATCH = 16;
static constexpr int CW32_SMEM_N = 64;
static constexpr int CW32_SMEM_BITBUF_CAP = 128;
static constexpr int CW32_SMEM_MAX_NODES = 128;
static constexpr int CW32_SMEM_REPS = 16;

__global__ void cw32_huff_enc_smem_kernel(const uint8_t* __restrict__ in_all,
                                          uint8_t* __restrict__ bitbuf_all,
                                          int32_t* __restrict__ nbits_out,
                                          int32_t* __restrict__ root_out,
                                          uint64_t* __restrict__ d_cyc) {
  // Transposed layout [len][BATCH] (BATCH=16) for zero bank conflicts:
  // s_in(1KB) + s_bitbuf(2KB) + s_nbits/root(128B) + s_freq(4KB) +
  // s_node_{sym,freq,left,right}(16KB) + s_active(2KB) + s_codes(16KB) + s_clen(4KB)
  // = 46,208 B (45.125 KB <= 48 KB)
  __shared__ uint8_t s_in[CW32_SMEM_N][CW32_SMEM_BATCH];
  __shared__ uint8_t s_bitbuf[CW32_SMEM_BITBUF_CAP][CW32_SMEM_BATCH];
  __shared__ int32_t s_nbits[CW32_SMEM_BATCH];
  __shared__ int32_t s_root[CW32_SMEM_BATCH];
  __shared__ uint8_t s_freq[256][CW32_SMEM_BATCH];
  __shared__ int16_t s_node_sym[CW32_SMEM_MAX_NODES][CW32_SMEM_BATCH];
  __shared__ int16_t s_node_freq[CW32_SMEM_MAX_NODES][CW32_SMEM_BATCH];
  __shared__ int16_t s_node_left[CW32_SMEM_MAX_NODES][CW32_SMEM_BATCH];
  __shared__ int16_t s_node_right[CW32_SMEM_MAX_NODES][CW32_SMEM_BATCH];
  __shared__ int16_t s_active[CW32_SMEM_N][CW32_SMEM_BATCH];
  __shared__ uint32_t s_codes[256][CW32_SMEM_BATCH];
  __shared__ uint8_t s_clen[256][CW32_SMEM_BATCH];

  const int tid = threadIdx.x;
  constexpr int total_in = CW32_SMEM_BATCH * CW32_SMEM_N;
  for (int idx = tid; idx < total_in; idx += blockDim.x) {
    int b = idx / CW32_SMEM_N;
    int i = idx % CW32_SMEM_N;
    s_in[i][b] = in_all[idx];
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW32_SMEM_REPS; ++rep) {
    if (tid < CW32_SMEM_BATCH) {
      uint8_t xor_mask =
          (rep < CW32_SMEM_REPS - 1) ? static_cast<uint8_t>((rep + 1) & 0x07u) : 0u;

      for (int i = 0; i < 256; ++i) s_freq[i][tid] = 0u;
      for (int i = 0; i < CW32_SMEM_N; ++i) {
        uint8_t sym = static_cast<uint8_t>(s_in[i][tid] ^ xor_mask);
        s_freq[sym][tid] = static_cast<uint8_t>(s_freq[sym][tid] + 1u);
      }

      int32_t nn = 0;
      int32_t an = 0;
      for (int i = 0; i < 256; ++i) {
        uint8_t f = s_freq[i][tid];
        if (f > 0u) {
          s_node_sym[nn][tid] = static_cast<int16_t>(i);
          s_node_freq[nn][tid] = static_cast<int16_t>(f);
          s_node_left[nn][tid] = -1;
          s_node_right[nn][tid] = -1;
          s_active[an++][tid] = static_cast<int16_t>(nn++);
        }
      }

      if (an == 0) {
        s_nbits[tid] = 0;
        s_root[tid] = 0;
      } else {
        while (an > 1) {
          int32_t ia = 0;
          int16_t fa = s_node_freq[s_active[0][tid]][tid];
          for (int32_t i = 1; i < an; ++i) {
            int16_t fi = s_node_freq[s_active[i][tid]][tid];
            if (fi < fa) {
              fa = fi;
              ia = i;
            }
          }
          int16_t t = s_active[0][tid];
          s_active[0][tid] = s_active[ia][tid];
          s_active[ia][tid] = t;

          int32_t ib = 1;
          int16_t fb = s_node_freq[s_active[1][tid]][tid];
          for (int32_t i = 2; i < an; ++i) {
            int16_t fi = s_node_freq[s_active[i][tid]][tid];
            if (fi < fb) {
              fb = fi;
              ib = i;
            }
          }
          t = s_active[1][tid];
          s_active[1][tid] = s_active[ib][tid];
          s_active[ib][tid] = t;

          int16_t a = s_active[0][tid];
          int16_t bnode = s_active[1][tid];
          s_node_sym[nn][tid] = -1;
          s_node_freq[nn][tid] = static_cast<int16_t>(fa + fb);
          s_node_left[nn][tid] = a;
          s_node_right[nn][tid] = bnode;
          s_active[0][tid] = static_cast<int16_t>(nn++);
          s_active[1][tid] = s_active[an - 1][tid];
          an--;
        }
        int32_t root = s_active[0][tid];

        for (int i = 0; i < 256; ++i) {
          s_codes[i][tid] = 0u;
          s_clen[i][tid] = 0u;
        }

        int16_t st_idx[CW32_SMEM_N];
        uint32_t st_code[CW32_SMEM_N];
        uint8_t st_len[CW32_SMEM_N];
        int32_t sp = 0;
        st_idx[sp] = static_cast<int16_t>(root);
        st_code[sp] = 0u;
        st_len[sp] = 0u;
        sp++;
        while (sp > 0) {
          --sp;
          int16_t idx = st_idx[sp];
          uint32_t code = st_code[sp];
          uint8_t len = st_len[sp];
          int16_t lch = s_node_left[idx][tid];
          int16_t rch = s_node_right[idx][tid];
          if (lch < 0 && rch < 0) {
            int16_t sym = s_node_sym[idx][tid];
            if (sym >= 0) {
              s_codes[sym][tid] = code;
              s_clen[sym][tid] = (len != 0u) ? len : 1u;
            }
          } else {
            if (rch >= 0) {
              st_idx[sp] = rch;
              st_code[sp] = (code << 1) | 1u;
              st_len[sp] = static_cast<uint8_t>(len + 1u);
              sp++;
            }
            if (lch >= 0) {
              st_idx[sp] = lch;
              st_code[sp] = code << 1;
              st_len[sp] = static_cast<uint8_t>(len + 1u);
              sp++;
            }
          }
        }

        for (int i = 0; i < CW32_SMEM_BITBUF_CAP; ++i) {
          s_bitbuf[i][tid] = 0u;
        }

        int32_t bitpos = 0;
        int32_t overflow = 0;
        uint8_t cur_byte = 0u;
        for (int i = 0; i < CW32_SMEM_N && !overflow; ++i) {
          uint8_t s = static_cast<uint8_t>(s_in[i][tid] ^ xor_mask);
          int32_t L = static_cast<int32_t>(s_clen[s][tid]);
          uint32_t c = s_codes[s][tid];
          for (int32_t bit_i = L - 1; bit_i >= 0; --bit_i) {
            int32_t byte_i = bitpos >> 3;
            if (byte_i >= CW32_SMEM_BITBUF_CAP) {
              overflow = 1;
              break;
            }
            int32_t bit_off = 7 - (bitpos & 7);
            cur_byte = static_cast<uint8_t>(
                cur_byte | static_cast<uint8_t>(((c >> bit_i) & 1u) << bit_off));
            bitpos++;
            if ((bitpos & 7) == 0) {
              s_bitbuf[byte_i][tid] = cur_byte;
              cur_byte = 0u;
            }
          }
        }
        if ((bitpos & 7) != 0 && (bitpos >> 3) < CW32_SMEM_BITBUF_CAP) {
          s_bitbuf[bitpos >> 3][tid] = cur_byte;
        }

        if (overflow) {
          s_nbits[tid] = -1;
          s_root[tid] = -1;
        } else {
          s_nbits[tid] = bitpos;
          s_root[tid] = root;
        }
      }
    }
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  constexpr int total_out = CW32_SMEM_BATCH * CW32_SMEM_BITBUF_CAP;
  for (int idx = tid; idx < total_out; idx += blockDim.x) {
    int b = idx / CW32_SMEM_BITBUF_CAP;
    int i = idx % CW32_SMEM_BITBUF_CAP;
    bitbuf_all[idx] = s_bitbuf[i][b];
  }
  if (tid < CW32_SMEM_BATCH) {
    nbits_out[tid] = s_nbits[tid];
    root_out[tid] = s_root[tid];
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
    std::fprintf(stderr, "Unsupported --impl %s for cw32_huff_enc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int batch = CW32_SMEM_BATCH;
    constexpr int32_t n = CW32_SMEM_N;
    constexpr int32_t bitbuf_cap = CW32_SMEM_BITBUF_CAP;
    constexpr size_t total_symbols = static_cast<size_t>(batch) * static_cast<size_t>(n);
    constexpr size_t total_bitbuf = static_cast<size_t>(batch) * static_cast<size_t>(bitbuf_cap);

    std::vector<uint8_t> h_in(total_symbols);
    std::vector<uint8_t> h_bitbuf(total_bitbuf, 0u);
    std::vector<int32_t> h_nbits(batch, 0);
    std::vector<int32_t> h_root(batch, 0);

    for (int b = 0; b < batch; ++b) {
      uint8_t* dst = h_in.data() + static_cast<size_t>(b) * n;
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x9E3779B9u;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        uint32_t r = (st >> 16) & 0xFFu;
        uint8_t sym = 0;
        if (r < 80u) sym = 'a';
        else if (r < 130u) sym = 'b';
        else if (r < 170u) sym = 'c';
        else if (r < 200u) sym = 'd';
        else if (r < 220u) sym = 'e';
        else if (r < 235u) sym = 'f';
        else sym = static_cast<uint8_t>('g' + (r % 10u));
        dst[i] = sym;
      }
    }

    uint8_t *d_in = nullptr, *d_bitbuf = nullptr;
    int32_t *d_nbits = nullptr, *d_root = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total_symbols * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_bitbuf, total_bitbuf * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_nbits, static_cast<size_t>(batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_root, static_cast<size_t>(batch) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total_symbols * sizeof(uint8_t),
                            cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw32_huff_enc_smem_kernel<<<1, CW32_SMEM_THREADS>>>(d_in, d_bitbuf, d_nbits,
                                                          d_root, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_bitbuf.data(), d_bitbuf, total_bitbuf * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_nbits.data(), d_nbits, static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_root.data(), d_root, static_cast<size_t>(batch) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = total_symbols;
    if (cli.verify) {
      std::vector<uint8_t> ref_bitbuf(bitbuf_cap, 0u);
      std::vector<uint32_t> ref_codes(256, 0u);
      std::vector<int32_t> ref_clen(256, 0);
      std::vector<HuffNode> ref_nodes(512);
      vs.mode = "full";
      vs.checked_elements = total_symbols;

      for (int b = 0; b < batch; ++b) {
        int32_t ref_nbits = 0, ref_nnodes = 0;
        int32_t ref_root = Huffman_encode(
            h_in.data() + static_cast<size_t>(b) * n, n, ref_bitbuf.data(),
            bitbuf_cap, ref_codes.data(), ref_clen.data(), &ref_nbits,
            ref_nodes.data(), &ref_nnodes);
        if (h_root[b] != ref_root || h_nbits[b] != ref_nbits) {
          ++vs.mismatch_count;
          vs.max_abs_err = 1.0;
          continue;
        }
        int32_t nbytes = (ref_nbits + 7) / 8;
        const uint8_t* got = h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_cap;
        for (int32_t i = 0; i < nbytes; ++i) {
          if (got[i] != ref_bitbuf[i]) {
            ++vs.mismatch_count;
            double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_bitbuf[i]));
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          }
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_bitbuf));
    CUDA_CHECK(cudaFree(d_nbits));
    CUDA_CHECK(cudaFree(d_root));
    CUDA_CHECK(cudaFree(d_cyc));

    double total_out_bytes = 0.0;
    for (int b = 0; b < batch; ++b) {
      if (h_nbits[b] > 0) total_out_bytes += static_cast<double>((h_nbits[b] + 7) / 8);
    }

    BenchRecord rec;
    rec.case_id = "cw32_huff_enc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "uint8";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n) +
                     ",reps=" + std::to_string(CW32_SMEM_REPS);
    rec.denom_type = "symbol";
    rec.denom_count = static_cast<uint64_t>(CW32_SMEM_REPS) *
                      static_cast<uint64_t>(total_symbols);
    rec.flops = 0.0;
    rec.bytes_moved = static_cast<double>(CW32_SMEM_REPS) *
                      (static_cast<double>(total_symbols) + total_out_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW32_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, B=16, 16 reps, 45.1KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int batch = 1;
  int32_t n = 18;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    batch = 1;
    n = 18;
  } else if (cli.tier == "sm1") {
    batch = 128;
    n = 128;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    batch = 8192;
    n = 128;
  } else if (cli.tier == "custom") {
    batch = (batch_override > 0) ? batch_override : 1024;
    n = (n_override > 0) ? n_override : 128;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (batch_override > 0) batch = batch_override;
  if (n_override > 0) n = n_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  const int32_t bitbuf_cap = n * 2 + 32;
  const size_t total_symbols = static_cast<size_t>(batch) * static_cast<size_t>(n);
  const size_t total_bitbuf = static_cast<size_t>(batch) * static_cast<size_t>(bitbuf_cap);

  std::vector<uint8_t> h_in(total_symbols);
  std::vector<uint8_t> h_bitbuf(total_bitbuf, 0u);
  std::vector<int32_t> h_nbits(batch, 0);
  std::vector<int32_t> h_root(batch, 0);

  const uint8_t ref_msg[18] = {'a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c',
                               'c', 'd', 'd', 'd', 'e', 'e', 'f', 'f', 'g'};
  for (int b = 0; b < batch; ++b) {
    uint8_t* dst = h_in.data() + static_cast<size_t>(b) * n;
    if (b == 0 && n == 18) {
      std::memcpy(dst, ref_msg, 18);
    } else {
      uint32_t st = static_cast<uint32_t>(b) * 2654435761u + 0x9E3779B9u;
      for (int32_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        uint32_t r = (st >> 16) & 0xFFu;
        // Skewed symbol distribution over 16 symbols for realistic Huffman compression.
        uint8_t sym = 0;
        if (r < 80u) sym = 'a';
        else if (r < 130u) sym = 'b';
        else if (r < 170u) sym = 'c';
        else if (r < 200u) sym = 'd';
        else if (r < 220u) sym = 'e';
        else if (r < 235u) sym = 'f';
        else sym = static_cast<uint8_t>('g' + (r % 10u));
        dst[i] = sym;
      }
    }
  }

  const int threads = (batch < 128) ? ((batch + 31) / 32 * 32) : 128;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 8) blocks = dev.total_sms * 8;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;
  const int max_workers = blocks * threads;

  uint8_t *d_in = nullptr, *d_bitbuf = nullptr;
  int32_t *d_nbits = nullptr, *d_root = nullptr;
  HuffEncScratch* d_scratch = nullptr;

  CUDA_CHECK(cudaMalloc(&d_in, total_symbols * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_bitbuf, total_bitbuf * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_nbits, static_cast<size_t>(batch) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_root, static_cast<size_t>(batch) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_scratch, static_cast<size_t>(max_workers) * sizeof(HuffEncScratch)));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total_symbols * sizeof(uint8_t),
                          cudaMemcpyHostToDevice));
  });

  auto launch = [&](uint32_t* sm_hits) {
    cw32_huff_enc_kernel<<<blocks, threads>>>(d_in, d_bitbuf, d_nbits, d_root,
                                              d_scratch, batch, n, bitbuf_cap,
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
    CUDA_CHECK(cudaMemcpy(h_bitbuf.data(), d_bitbuf, total_bitbuf * sizeof(uint8_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nbits.data(), d_nbits, static_cast<size_t>(batch) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_root.data(), d_root, static_cast<size_t>(batch) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = total_symbols;
  if (cli.verify) {
    const int verify_batch = (batch < 64) ? batch : 64;
    std::vector<uint8_t> ref_bitbuf(bitbuf_cap, 0u);
    std::vector<uint32_t> ref_codes(256, 0u);
    std::vector<int32_t> ref_clen(256, 0);
    std::vector<HuffNode> ref_nodes(512);
    vs.mode = (verify_batch == batch) ? "full" : "sample64";
    vs.checked_elements = static_cast<size_t>(verify_batch) * static_cast<size_t>(n);

    for (int b = 0; b < verify_batch; ++b) {
      int32_t ref_nbits = 0, ref_nnodes = 0;
      int32_t ref_root = Huffman_encode(
          h_in.data() + static_cast<size_t>(b) * n, n, ref_bitbuf.data(),
          bitbuf_cap, ref_codes.data(), ref_clen.data(), &ref_nbits,
          ref_nodes.data(), &ref_nnodes);
      if (h_root[b] != ref_root || h_nbits[b] != ref_nbits) {
        ++vs.mismatch_count;
        vs.max_abs_err = 1.0;
        continue;
      }
      int32_t nbytes = (ref_nbits + 7) / 8;
      const uint8_t* got = h_bitbuf.data() + static_cast<size_t>(b) * bitbuf_cap;
      for (int32_t i = 0; i < nbytes; ++i) {
        if (got[i] != ref_bitbuf[i]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_bitbuf[i]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_bitbuf));
  CUDA_CHECK(cudaFree(d_nbits));
  CUDA_CHECK(cudaFree(d_root));
  CUDA_CHECK(cudaFree(d_scratch));

  double total_out_bytes = 0.0;
  for (int b = 0; b < batch; ++b) {
    if (h_nbits[b] > 0) total_out_bytes += static_cast<double>((h_nbits[b] + 7) / 8);
  }

  BenchRecord rec;
  rec.case_id = "cw32_huff_enc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "uint8";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",N=" + std::to_string(n);
  rec.denom_type = "symbol";
  rec.denom_count = static_cast<uint64_t>(total_symbols);
  rec.flops = 0.0;
  rec.bytes_moved = static_cast<double>(total_symbols) + total_out_bytes;
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched integer Huffman encoder (1 thread/block, iterative DFS); CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
