// ============================================================================
// File: backends/gpu_nv/case_world/cw34_pkt_proc.cu
// Description:
//     CUDA/HIP-compatible benchmark for Case World 34: Match-Action Table (MAT)
//     Packet Processor (int32).
//     Links directly against app/case_world/34_packet_proc/cw34_packet_proc.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU golden verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
int32_t packet_proc(int32_t* buf, int32_t n_pkt,
                    const int32_t* rules, int32_t n_rule);
}

static constexpr int32_t CW34_N_PKT_W = 8;
static constexpr int32_t CW34_N_RULE_W = 4;
static constexpr int32_t CW34_PKT_DST = 0;
static constexpr int32_t CW34_PKT_SRC = 1;
static constexpr int32_t CW34_PKT_PROTO = 2;
static constexpr int32_t CW34_PKT_TTL = 3;
static constexpr int32_t CW34_PKT_PAY = 4;
static constexpr int32_t CW34_PKT_STATUS = 5;
static constexpr int32_t CW34_PKT_PORT = 6;
static constexpr int32_t CW34_PKT_HIT = 7;
static constexpr int32_t CW34_ACT_DROP = 0;
static constexpr int32_t CW34_ACT_REWRITE = 1;
static constexpr int32_t CW34_ACT_SPORT = 2;
static constexpr int32_t CW34_WC = -1;

__global__ void cw34_pkt_proc_kernel(const int32_t* __restrict__ in_buf,
                                     int32_t* __restrict__ out_buf,
                                     int32_t n_pkt,
                                     const int32_t* __restrict__ rules,
                                     int32_t n_rule, uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int32_t p = tid; p < n_pkt; p += stride) {
    const int32_t* pin = in_buf + static_cast<size_t>(p) * CW34_N_PKT_W;
    int32_t* pout = out_buf + static_cast<size_t>(p) * CW34_N_PKT_W;

    int32_t dst = pin[CW34_PKT_DST];
    int32_t src = pin[CW34_PKT_SRC];
    int32_t proto = pin[CW34_PKT_PROTO];
    int32_t ttl = pin[CW34_PKT_TTL];
    int32_t pay = pin[CW34_PKT_PAY];

    int32_t hit = -1;
    int32_t act = CW34_ACT_DROP;
    int32_t arg = 0;

    if (ttl > 0) {
      for (int32_t r = 0; r < n_rule; ++r) {
        const int32_t* rule = rules + r * CW34_N_RULE_W;
        int32_t rd = rule[0];
        int32_t rp = rule[1];
        if ((rd == CW34_WC || rd == dst) && (rp == CW34_WC || rp == proto)) {
          hit = r;
          act = rule[2];
          arg = rule[3];
          break;
        }
      }
    }

    int32_t status = 1;
    int32_t port = -1;
    if (hit >= 0 && ttl > 0 && (act == CW34_ACT_REWRITE || act == CW34_ACT_SPORT)) {
      if (act == CW34_ACT_REWRITE) {
        dst = arg;
        port = 0;
      } else {
        port = arg;
      }
      ttl = ttl - 1;
      status = 0;
    }

    pout[CW34_PKT_DST] = dst;
    pout[CW34_PKT_SRC] = src;
    pout[CW34_PKT_PROTO] = proto;
    pout[CW34_PKT_TTL] = ttl;
    pout[CW34_PKT_PAY] = pay;
    pout[CW34_PKT_STATUS] = status;
    pout[CW34_PKT_PORT] = port;
    pout[CW34_PKT_HIT] = hit;
  }
}

static constexpr int CW34_SMEM_THREADS = 512;
static constexpr int CW34_SMEM_N_PKT = 512;
static constexpr int CW34_SMEM_N_RULE = 16;
static constexpr int CW34_SMEM_REPS = 64;

__global__ void cw34_pkt_proc_smem_kernel(const int32_t* __restrict__ in_buf,
                                          int32_t* __restrict__ out_buf,
                                          const int32_t* __restrict__ rules,
                                          uint64_t* __restrict__ d_cyc) {
  // Transposed layout [field][N_PKT] for zero bank conflicts:
  // 8*512*4 (16KB) + 8*512*4 (16KB) + 16*4*4 (256B) = 32.25KB <= 48KB
  __shared__ int32_t s_in[CW34_N_PKT_W][CW34_SMEM_N_PKT];
  __shared__ int32_t s_out[CW34_N_PKT_W][CW34_SMEM_N_PKT];
  __shared__ int32_t s_rules[CW34_SMEM_N_RULE * CW34_N_RULE_W];

  const int tid = threadIdx.x;
  for (int i = tid; i < CW34_SMEM_N_RULE * CW34_N_RULE_W; i += blockDim.x) {
    s_rules[i] = rules[i];
  }
  for (int p = tid; p < CW34_SMEM_N_PKT; p += blockDim.x) {
    const int32_t* g_in = in_buf + static_cast<size_t>(p) * CW34_N_PKT_W;
    for (int w = 0; w < CW34_N_PKT_W; ++w) {
      s_in[w][p] = g_in[w];
    }
  }
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int rep = 0; rep < CW34_SMEM_REPS; ++rep) {
    int32_t pay_delta = (rep < CW34_SMEM_REPS - 1) ? (rep + 1) : 0;
    const int p = tid;
    int32_t dst = s_in[CW34_PKT_DST][p];
    int32_t src = s_in[CW34_PKT_SRC][p];
    int32_t proto = s_in[CW34_PKT_PROTO][p];
    int32_t ttl = s_in[CW34_PKT_TTL][p];
    int32_t pay = s_in[CW34_PKT_PAY][p] + pay_delta;

    int32_t hit = -1;
    int32_t act = CW34_ACT_DROP;
    int32_t arg = 0;

    if (ttl > 0) {
      for (int32_t r = 0; r < CW34_SMEM_N_RULE; ++r) {
        int32_t base = r * CW34_N_RULE_W;
        int32_t rd = s_rules[base + 0];
        int32_t rp = s_rules[base + 1];
        if ((rd == CW34_WC || rd == dst) && (rp == CW34_WC || rp == proto)) {
          hit = r;
          act = s_rules[base + 2];
          arg = s_rules[base + 3];
          break;
        }
      }
    }

    int32_t status = 1;
    int32_t port = -1;
    if (hit >= 0 && ttl > 0 &&
        (act == CW34_ACT_REWRITE || act == CW34_ACT_SPORT)) {
      if (act == CW34_ACT_REWRITE) {
        dst = arg;
        port = 0;
      } else {
        port = arg;
      }
      ttl = ttl - 1;
      status = 0;
    }

    s_out[CW34_PKT_DST][p] = dst;
    s_out[CW34_PKT_SRC][p] = src;
    s_out[CW34_PKT_PROTO][p] = proto;
    s_out[CW34_PKT_TTL][p] = ttl;
    s_out[CW34_PKT_PAY][p] = pay;
    s_out[CW34_PKT_STATUS][p] = status;
    s_out[CW34_PKT_PORT][p] = port;
    s_out[CW34_PKT_HIT][p] = hit;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  for (int p = tid; p < CW34_SMEM_N_PKT; p += blockDim.x) {
    int32_t* g_out = out_buf + static_cast<size_t>(p) * CW34_N_PKT_W;
    for (int w = 0; w < CW34_N_PKT_W; ++w) {
      g_out[w] = s_out[w][p];
    }
  }
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int rules_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--rules" && i + 1 < argc) {
      rules_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr, "Unsupported --impl %s for cw34_pkt_proc (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    constexpr int32_t n_pkt = CW34_SMEM_N_PKT;
    constexpr int32_t n_rule = CW34_SMEM_N_RULE;

    std::vector<int32_t> h_rules(static_cast<size_t>(n_rule) * CW34_N_RULE_W);
    for (int32_t r = 0; r < n_rule; ++r) {
      int32_t* rule = h_rules.data() + static_cast<size_t>(r) * CW34_N_RULE_W;
      if (r == n_rule - 1) {
        rule[0] = CW34_WC;
        rule[1] = 1;
        rule[2] = CW34_ACT_SPORT;
        rule[3] = 7;
      } else if (r % 3 == 0) {
        rule[0] = 10 + r;
        rule[1] = 6;
        rule[2] = CW34_ACT_REWRITE;
        rule[3] = 100 + r;
      } else if (r % 3 == 1) {
        rule[0] = 10 + r;
        rule[1] = 17;
        rule[2] = CW34_ACT_DROP;
        rule[3] = 0;
      } else {
        rule[0] = 10 + r;
        rule[1] = CW34_WC;
        rule[2] = CW34_ACT_SPORT;
        rule[3] = (r % 8) + 1;
      }
    }

    constexpr size_t pkt_words = static_cast<size_t>(n_pkt) * CW34_N_PKT_W;
    std::vector<int32_t> h_in(pkt_words, 0);
    std::vector<int32_t> h_out(pkt_words, 0);
    const int32_t protos[4] = {6, 17, 1, 47};
    for (int32_t p = 0; p < n_pkt; ++p) {
      int32_t* pkt = h_in.data() + static_cast<size_t>(p) * CW34_N_PKT_W;
      pkt[CW34_PKT_DST] = (p % 5 == 4) ? 99 : (10 + (p % (n_rule + 2)));
      pkt[CW34_PKT_SRC] = p + 1;
      pkt[CW34_PKT_PROTO] = protos[p & 3];
      pkt[CW34_PKT_TTL] = (p % 19 == 0) ? 0 : ((p % 16) + 1);
      pkt[CW34_PKT_PAY] = (p * 13) & 0xFFFF;
      pkt[CW34_PKT_STATUS] = 0;
      pkt[CW34_PKT_PORT] = 0;
      pkt[CW34_PKT_HIT] = 0;
    }

    int32_t *d_in = nullptr, *d_out = nullptr, *d_rules = nullptr;
    uint64_t* d_cyc = nullptr;
    const size_t pkt_bytes = pkt_words * sizeof(int32_t);
    const size_t rule_bytes = h_rules.size() * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_in, pkt_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, pkt_bytes));
    CUDA_CHECK(cudaMalloc(&d_rules, rule_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), pkt_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_rules, h_rules.data(), rule_bytes, cudaMemcpyHostToDevice));
    });

    auto launch_smem = [&]() {
      cw34_pkt_proc_smem_kernel<<<1, CW34_SMEM_THREADS>>>(d_in, d_out, d_rules, d_cyc);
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
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, pkt_bytes, cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = pkt_words;
    if (cli.verify) {
      std::vector<int32_t> h_ref(h_in.begin(), h_in.end());
      int32_t ref_fwd = packet_proc(h_ref.data(), n_pkt, h_rules.data(), n_rule);
      int32_t gpu_fwd = 0;
      vs.mode = "full";
      vs.checked_elements = pkt_words;
      for (int32_t p = 0; p < n_pkt; ++p) {
        size_t off = static_cast<size_t>(p) * CW34_N_PKT_W;
        if (h_out[off + CW34_PKT_STATUS] == 0) ++gpu_fwd;
        for (int32_t w = 0; w < CW34_N_PKT_W; ++w) {
          if (h_out[off + w] != h_ref[off + w]) {
            ++vs.mismatch_count;
            double diff = std::fabs(static_cast<double>(h_out[off + w]) -
                                    static_cast<double>(h_ref[off + w]));
            if (diff > vs.max_abs_err) vs.max_abs_err = diff;
          }
        }
      }
      if (gpu_fwd != ref_fwd) ++vs.mismatch_count;
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_rules));
    CUDA_CHECK(cudaFree(d_cyc));

    BenchRecord rec;
    rec.case_id = "cw34_pkt_proc";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "P=" + std::to_string(n_pkt) + ",R=" + std::to_string(n_rule) +
                     ",reps=" + std::to_string(CW34_SMEM_REPS);
    rec.denom_type = "packet";
    rec.denom_count = static_cast<uint64_t>(CW34_SMEM_REPS) *
                      static_cast<uint64_t>(n_pkt);
    rec.flops = 0.0;
    rec.bytes_moved = static_cast<double>(CW34_SMEM_REPS) * 2.0 * static_cast<double>(pkt_bytes);
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(CW34_SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = calc_median(cyc_samples);
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "in-SMEM/LDS pure compute (grid=1, block=256, 64 reps, 32.25KB SMEM, clock64)";

    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n_pkt = 5;
  int32_t n_rule = 3;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n_pkt = 5;
    n_rule = 3;
  } else if (cli.tier == "sm1") {
    n_pkt = 16384;
    n_rule = 16;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n_pkt = 1 << 20;  // 1,048,576 packets (32 MB in + 32 MB out)
    n_rule = 16;
  } else if (cli.tier == "custom") {
    n_pkt = (n_override > 0) ? n_override : 65536;
    n_rule = (rules_override > 0) ? rules_override : 16;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n_pkt = n_override;
  if (rules_override > 0) n_rule = rules_override;
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_rules(static_cast<size_t>(n_rule) * CW34_N_RULE_W);
  if (cli.tier == "upu" && n_pkt == 5 && n_rule == 3) {
    const int32_t ref_rules[12] = {
        10, 6, CW34_ACT_REWRITE, 20,
        11, 17, CW34_ACT_DROP, 0,
        CW34_WC, 1, CW34_ACT_SPORT, 7
    };
    std::memcpy(h_rules.data(), ref_rules, sizeof(ref_rules));
  } else {
    for (int32_t r = 0; r < n_rule; ++r) {
      int32_t* rule = h_rules.data() + static_cast<size_t>(r) * CW34_N_RULE_W;
      if (r == n_rule - 1) {
        rule[0] = CW34_WC;
        rule[1] = 1;
        rule[2] = CW34_ACT_SPORT;
        rule[3] = 7;
      } else if (r % 3 == 0) {
        rule[0] = 10 + r;
        rule[1] = 6;
        rule[2] = CW34_ACT_REWRITE;
        rule[3] = 100 + r;
      } else if (r % 3 == 1) {
        rule[0] = 10 + r;
        rule[1] = 17;
        rule[2] = CW34_ACT_DROP;
        rule[3] = 0;
      } else {
        rule[0] = 10 + r;
        rule[1] = CW34_WC;
        rule[2] = CW34_ACT_SPORT;
        rule[3] = (r % 8) + 1;
      }
    }
  }

  const size_t pkt_words = static_cast<size_t>(n_pkt) * CW34_N_PKT_W;
  std::vector<int32_t> h_in(pkt_words, 0);
  std::vector<int32_t> h_out(pkt_words, 0);

  if (cli.tier == "upu" && n_pkt == 5 && n_rule == 3) {
    h_in[0]  = 10; h_in[1]  = 1; h_in[2]  = 6;  h_in[3]  = 8; h_in[4]  = 100;
    h_in[8]  = 11; h_in[9]  = 2; h_in[10] = 17; h_in[11] = 4; h_in[12] = 200;
    h_in[16] = 12; h_in[17] = 3; h_in[18] = 1;  h_in[19] = 0; h_in[20] = 300;
    h_in[24] = 99; h_in[25] = 4; h_in[26] = 6;  h_in[27] = 5; h_in[28] = 400;
    h_in[32] = 55; h_in[33] = 5; h_in[34] = 1;  h_in[35] = 4; h_in[36] = 500;
  } else {
    const int32_t protos[4] = {6, 17, 1, 47};
    for (int32_t p = 0; p < n_pkt; ++p) {
      int32_t* pkt = h_in.data() + static_cast<size_t>(p) * CW34_N_PKT_W;
      pkt[CW34_PKT_DST] = (p % 5 == 4) ? 99 : (10 + (p % (n_rule + 2)));
      pkt[CW34_PKT_SRC] = p + 1;
      pkt[CW34_PKT_PROTO] = protos[p & 3];
      pkt[CW34_PKT_TTL] = (p % 19 == 0) ? 0 : ((p % 16) + 1);
      pkt[CW34_PKT_PAY] = (p * 13) & 0xFFFF;
      pkt[CW34_PKT_STATUS] = 0;
      pkt[CW34_PKT_PORT] = 0;
      pkt[CW34_PKT_HIT] = 0;
    }
  }

  int32_t *d_in = nullptr, *d_out = nullptr, *d_rules = nullptr;
  size_t pkt_bytes = pkt_words * sizeof(int32_t);
  size_t rule_bytes = h_rules.size() * sizeof(int32_t);
  CUDA_CHECK(cudaMalloc(&d_in, pkt_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, pkt_bytes));
  CUDA_CHECK(cudaMalloc(&d_rules, rule_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), pkt_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rules, h_rules.data(), rule_bytes, cudaMemcpyHostToDevice));
  });

  const int threads = (n_pkt < 256) ? ((n_pkt + 31) / 32 * 32) : 256;
  int blocks = (n_pkt + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw34_pkt_proc_kernel<<<blocks, threads>>>(d_in, d_out, n_pkt, d_rules,
                                              n_rule, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, pkt_bytes, cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = pkt_words;
  if (cli.verify) {
    const int32_t verify_n = (n_pkt < 4096) ? n_pkt : 4096;
    const size_t verify_words = static_cast<size_t>(verify_n) * CW34_N_PKT_W;
    std::vector<int32_t> h_ref(h_in.begin(), h_in.begin() + verify_words);
    int32_t ref_fwd = packet_proc(h_ref.data(), verify_n, h_rules.data(), n_rule);
    int32_t gpu_fwd = 0;
    vs.mode = (verify_n == n_pkt) ? "full" : "sample4096";
    vs.checked_elements = verify_words;

    for (int32_t p = 0; p < verify_n; ++p) {
      size_t off = static_cast<size_t>(p) * CW34_N_PKT_W;
      if (h_out[off + CW34_PKT_STATUS] == 0) ++gpu_fwd;
      for (int32_t w = 0; w < CW34_N_PKT_W; ++w) {
        if (h_out[off + w] != h_ref[off + w]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(h_out[off + w]) -
                                  static_cast<double>(h_ref[off + w]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    if (gpu_fwd != ref_fwd) ++vs.mismatch_count;
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_rules));

  BenchRecord rec;
  rec.case_id = "cw34_pkt_proc";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "P=" + std::to_string(n_pkt) + ",R=" + std::to_string(n_rule);
  rec.denom_type = "packet";
  rec.denom_count = static_cast<uint64_t>(n_pkt);
  rec.flops = 0.0;
  rec.bytes_moved = 2.0 * static_cast<double>(pkt_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "parallel MAT packet processor (1 thread/packet, non-destructive out); INT32 CUDA/HIP portable";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
