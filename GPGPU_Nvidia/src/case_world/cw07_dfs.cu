// ============================================================================
// File: backends/gpu_nv/case_world/cw07_dfs.cu
// Description:
//     CUDA/HIP-compatible benchmark for cw07 DFS (CSR directed graph depth-
//     first search in int32, exact pre-order matching recursive C reference).
//     Links directly against app/case_world/07_DFS/cw07_DFS.c
//     (-DL1_REFERENCE_ONLY) as the single source of truth for CPU verification.
// ============================================================================

#include "../gpu_bench.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
void DFS(int32_t n, const int32_t* offsets, const int32_t* edges,
         int32_t start, int32_t* order, int32_t* order_n);
}

static constexpr int32_t kMaxNodes = 128;

__device__ __forceinline__ bool bit_test(const uint64_t vis[2], int32_t v) {
  return ((vis[v >> 6] >> (v & 63)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ void bit_set(uint64_t vis[2], int32_t v) {
  vis[v >> 6] |= (1ULL << (v & 63));
}

__global__ void cw07_dfs_kernel(int32_t n, const int32_t* __restrict__ offsets,
                                const int32_t* __restrict__ edges,
                                const int32_t* __restrict__ starts, int batch,
                                int32_t* __restrict__ orders,
                                int32_t* __restrict__ order_ns,
                                uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int b = tid; b < batch; b += stride) {
    int32_t start = starts[b];
    if (n <= 0 || n > kMaxNodes || start < 0 || start >= n) {
      order_ns[b] = 0;
      continue;
    }

    uint64_t vis[2] = {0ULL, 0ULL};
    int32_t stk_u[kMaxNodes];
    int32_t stk_e[kMaxNodes];
    int32_t out_buf[kMaxNodes];
    int32_t sp = 0;
    int32_t cnt = 0;

    bit_set(vis, start);
    out_buf[cnt++] = start;
    stk_u[sp] = start;
    stk_e[sp] = offsets[start];
    ++sp;

    while (sp > 0) {
      int32_t u = stk_u[sp - 1];
      int32_t e = stk_e[sp - 1];
      int32_t e_end = offsets[u + 1];
      bool pushed = false;
      while (e < e_end) {
        int32_t v = edges[e++];
        if (v >= 0 && v < n && !bit_test(vis, v)) {
          stk_e[sp - 1] = e;
          bit_set(vis, v);
          out_buf[cnt++] = v;
          stk_u[sp] = v;
          stk_e[sp] = offsets[v];
          ++sp;
          pushed = true;
          break;
        }
      }
      if (!pushed) {
        --sp;
      }
    }

    int32_t* dst = orders + static_cast<size_t>(b) * static_cast<size_t>(n);
    for (int32_t i = 0; i < cnt; ++i) {
      dst[i] = out_buf[i];
    }
    order_ns[b] = cnt;
  }
}

static constexpr int SMEM_V = 64;
static constexpr int SMEM_MAX_E = 512;
static constexpr int SMEM_BATCH = 128;
static constexpr int SMEM_THREADS = 128;
static constexpr int SMEM_REPS = 32;

__global__ void cw07_dfs_smem_kernel(const int32_t* __restrict__ offsets,
                                     const int32_t* __restrict__ edges,
                                     int32_t num_edges,
                                     const int32_t* __restrict__ starts,
                                     int32_t* __restrict__ orders,
                                     int32_t* __restrict__ order_ns, int reps,
                                     uint64_t* __restrict__ d_cyc) {
  __shared__ int32_t s_off[SMEM_V + 1];
  __shared__ int32_t s_edges[SMEM_MAX_E];
  __shared__ int32_t s_starts[SMEM_BATCH];
  __shared__ int32_t s_order_ns[SMEM_BATCH];
  __shared__ int32_t s_orders[SMEM_V][SMEM_BATCH];

  const int tid = threadIdx.x;
  if (tid <= SMEM_V) s_off[tid] = offsets[tid];
  for (int i = tid; i < num_edges; i += SMEM_THREADS) s_edges[i] = edges[i];
  s_starts[tid] = starts[tid];
  __syncthreads();

  uint64_t t0 = 0;
  if (tid == 0) t0 = static_cast<uint64_t>(clock64());
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
    int32_t start = (s_starts[tid] + (reps - 1 - r)) & (SMEM_V - 1);
    uint64_t vis = 1ULL << start;
    int32_t stk_u[SMEM_V];
    int32_t stk_e[SMEM_V];
    int32_t sp = 0, cnt = 0;
    s_orders[cnt++][tid] = start;
    stk_u[sp] = start;
    stk_e[sp] = s_off[start];
    ++sp;
    while (sp > 0) {
      int32_t u = stk_u[sp - 1];
      int32_t e = stk_e[sp - 1];
      int32_t e_end = s_off[u + 1];
      bool pushed = false;
      while (e < e_end) {
        int32_t v = s_edges[e++];
        uint64_t bit = 1ULL << v;
        if (v >= 0 && v < SMEM_V && (vis & bit) == 0ULL) {
          stk_e[sp - 1] = e;
          vis |= bit;
          s_orders[cnt++][tid] = v;
          stk_u[sp] = v;
          stk_e[sp] = s_off[v];
          ++sp;
          pushed = true;
          break;
        }
      }
      if (!pushed) --sp;
    }
    s_order_ns[tid] = cnt;
    asm volatile("" ::: "memory");
  }

  __syncthreads();
  if (tid == 0) {
    d_cyc[0] = static_cast<uint64_t>(clock64()) - t0;
  }

  int32_t cnt = s_order_ns[tid];
  order_ns[tid] = cnt;
  for (int32_t i = 0; i < cnt; ++i) {
    orders[tid * SMEM_V + i] = s_orders[i][tid];
  }
}

static void build_csr_graph(int32_t n, std::vector<int32_t>& offsets,
                            std::vector<int32_t>& edges) {
  offsets.assign(static_cast<size_t>(n) + 1, 0);
  edges.clear();
  int32_t active_n = (n > 2) ? (n - 1) : n;  // Leave node n-1 unreachable.
  for (int32_t u = 0; u < n; ++u) {
    offsets[u] = static_cast<int32_t>(edges.size());
    if (u < active_n) {
      int32_t nbrs[4] = {
          (u + 1) % active_n,
          (u + 3) % active_n,
          (u * 5 + 7) % active_n,
          (u * 11 + 2) % active_n,
      };
      for (int k = 0; k < 4; ++k) {
        if (nbrs[k] != u) {
          edges.push_back(nbrs[k]);
        }
      }
    }
  }
  offsets[n] = static_cast<int32_t>(edges.size());
}

int main(int argc, char** argv) {
  CommonCli cli;
  int n_override = -1;
  int batch_override = -1;

  for (int i = 1; i < argc; ++i) {
    if (parse_common_flag(argc, argv, i, cli)) continue;
    std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      n_override = std::atoi(argv[++i]);
    } else if (arg == "--batch" && i + 1 < argc) {
      batch_override = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cli.impl != "cuda_core") {
    std::fprintf(stderr,
                 "Unsupported --impl %s for cw07_dfs (only cuda_core)\n",
                 cli.impl.c_str());
    return 1;
  }

  GpuDeviceSummary dev = query_gpu_device(cli.device);

  if (cli.tier == "smem") {
    const int32_t n = SMEM_V;
    const int batch = SMEM_BATCH;
    std::vector<int32_t> h_offsets, h_edges;
    build_csr_graph(n, h_offsets, h_edges);
    int32_t num_edges = static_cast<int32_t>(h_edges.size());
    std::vector<int32_t> h_starts(batch);
    for (int b = 0; b < batch; ++b) h_starts[b] = b % n;
    uint64_t base_nodes = static_cast<uint64_t>(batch) * n;
    std::vector<int32_t> h_orders(static_cast<size_t>(base_nodes), -1);
    std::vector<int32_t> h_order_ns(batch, 0);

    size_t off_bytes = h_offsets.size() * sizeof(int32_t);
    size_t edge_bytes = h_edges.size() * sizeof(int32_t);
    size_t start_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
    size_t ord_bytes = static_cast<size_t>(base_nodes) * sizeof(int32_t);

    int32_t *d_offsets = nullptr, *d_edges = nullptr, *d_starts = nullptr;
    int32_t *d_orders = nullptr, *d_order_ns = nullptr;
    uint64_t* d_cyc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_offsets, off_bytes));
    CUDA_CHECK(cudaMalloc(&d_edges, edge_bytes));
    CUDA_CHECK(cudaMalloc(&d_starts, start_bytes));
    CUDA_CHECK(cudaMalloc(&d_orders, ord_bytes));
    CUDA_CHECK(cudaMalloc(&d_order_ns, start_bytes));
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(uint64_t)));

    double h2d_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), off_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_edges, h_edges.data(), edge_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_starts, h_starts.data(), start_bytes, cudaMemcpyHostToDevice));
    });

    auto launch = [&]() {
      cw07_dfs_smem_kernel<<<1, SMEM_THREADS>>>(
          d_offsets, d_edges, num_edges, d_starts, d_orders, d_order_ns,
          SMEM_REPS, d_cyc);
      CUDA_CHECK(cudaGetLastError());
    };

    TimingStats timing = measure_kernel_us(launch, cli.warmup, cli.iters);
    timing.h2d_us = h2d_us;
    uint64_t h_cyc = 0;
    timing.d2h_us = measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(h_orders.data(), d_orders, ord_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_order_ns.data(), d_order_ns, start_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    });

    VerifyStats vs;
    vs.total_elements = static_cast<size_t>(base_nodes) + batch;
    if (cli.verify) {
      vs.mode = "full";
      std::vector<int32_t> ref_order(n, -1);
      for (int b = 0; b < batch; ++b) {
        int32_t ref_on = 0;
        DFS(n, h_offsets.data(), h_edges.data(), h_starts[b], ref_order.data(), &ref_on);
        vs.checked_elements += static_cast<size_t>(ref_on) + 1;
        if (h_order_ns[b] != ref_on) ++vs.mismatch_count;
        int32_t cmp_n = (h_order_ns[b] < ref_on) ? h_order_ns[b] : ref_on;
        const int32_t* got = h_orders.data() + static_cast<size_t>(b) * n;
        for (int32_t i = 0; i < cmp_n; ++i) {
          if (got[i] != ref_order[i]) ++vs.mismatch_count;
        }
      }
      vs.passed = (vs.mismatch_count == 0);
    } else {
      vs.passed = true;
      vs.mode = "skipped";
    }

    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_starts));
    CUDA_CHECK(cudaFree(d_orders));
    CUDA_CHECK(cudaFree(d_order_ns));
    CUDA_CHECK(cudaFree(d_cyc));

    uint64_t total_nodes = base_nodes * static_cast<uint64_t>(SMEM_REPS);
    BenchRecord rec;
    rec.case_id = "cw07_dfs";
    rec.suite = "case_world";
    rec.tier = cli.tier;
    rec.impl = cli.impl;
    rec.precision = "int32";
    rec.uses_tensor_core_expected = false;
    rec.shape_desc = "B=" + std::to_string(batch) + ",V=" + std::to_string(n) +
                     ",E=" + std::to_string(num_edges) + ",reps=" + std::to_string(SMEM_REPS);
    rec.denom_type = "node";
    rec.denom_count = total_nodes;
    rec.flops = static_cast<double>(batch) * (n + num_edges) * SMEM_REPS;
    rec.bytes_moved = static_cast<double>(off_bytes + edge_bytes + start_bytes * 2 + ord_bytes) * SMEM_REPS;
    rec.grid_dim = "1";
    rec.block_dim = std::to_string(SMEM_THREADS);
    rec.active_sms = 1;
    rec.smem_hw_cycles = h_cyc;
    rec.timing = timing;
    rec.verify = vs;
    rec.notes = "smem-resident CSR DFS (transposed zero-bank-conflict, clock64)";
    emit_bench_result(dev, rec, cli.json_only);
    return (cli.verify && !vs.passed) ? 3 : 0;
  }

  int32_t n = 64;
  int batch = 1;
  int default_grid_cap = 0;
  if (cli.tier == "upu") {
    n = 64;
    batch = 1;
  } else if (cli.tier == "sm1") {
    n = 64;
    batch = 1024;
    default_grid_cap = 1;
  } else if (cli.tier == "full") {
    n = 64;
    batch = 32768;
  } else if (cli.tier == "custom") {
    n = (n_override > 0) ? n_override : 64;
    batch = (batch_override > 0) ? batch_override : 4096;
  } else {
    std::fprintf(stderr, "Unknown --tier: %s\n", cli.tier.c_str());
    return 1;
  }
  if (n_override > 0) n = n_override;
  if (batch_override > 0) batch = batch_override;
  if (n <= 0 || n > kMaxNodes) {
    std::fprintf(stderr, "Unsupported --n %d (must be 1..%d)\n", n, kMaxNodes);
    return 1;
  }
  int grid_cap = (cli.grid_cap > 0) ? cli.grid_cap : default_grid_cap;

  std::vector<int32_t> h_offsets, h_edges;
  build_csr_graph(n, h_offsets, h_edges);
  int32_t num_edges = static_cast<int32_t>(h_edges.size());

  std::vector<int32_t> h_starts(batch);
  for (int b = 0; b < batch; ++b) {
    h_starts[b] = b % n;
  }

  uint64_t total_nodes =
      static_cast<uint64_t>(batch) * static_cast<uint64_t>(n);
  std::vector<int32_t> h_orders(static_cast<size_t>(total_nodes), -1);
  std::vector<int32_t> h_order_ns(batch, 0);

  size_t off_bytes = h_offsets.size() * sizeof(int32_t);
  size_t edge_bytes = h_edges.size() * sizeof(int32_t);
  size_t start_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  size_t ord_bytes = static_cast<size_t>(total_nodes) * sizeof(int32_t);

  int32_t *d_offsets = nullptr, *d_edges = nullptr, *d_starts = nullptr;
  int32_t *d_orders = nullptr, *d_order_ns = nullptr;
  CUDA_CHECK(cudaMalloc(&d_offsets, off_bytes));
  CUDA_CHECK(cudaMalloc(&d_edges, edge_bytes));
  CUDA_CHECK(cudaMalloc(&d_starts, start_bytes));
  CUDA_CHECK(cudaMalloc(&d_orders, ord_bytes));
  CUDA_CHECK(cudaMalloc(&d_order_ns, start_bytes));

  double h2d_us = measure_once_us([&]() {
    CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), off_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_edges, h_edges.data(), edge_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_starts, h_starts.data(), start_bytes,
                          cudaMemcpyHostToDevice));
  });

  const int threads = (batch < 256) ? ((batch + 31) / 32 * 32) : 256;
  int blocks = (batch + threads - 1) / threads;
  if (blocks > dev.total_sms * 32) blocks = dev.total_sms * 32;
  if (grid_cap > 0 && blocks > grid_cap) blocks = grid_cap;
  if (blocks < 1) blocks = 1;

  auto launch = [&](uint32_t* sm_hits) {
    cw07_dfs_kernel<<<blocks, threads>>>(n, d_offsets, d_edges, d_starts, batch,
                                         d_orders, d_order_ns, sm_hits);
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
    CUDA_CHECK(cudaMemcpy(h_orders.data(), d_orders, ord_bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_order_ns.data(), d_order_ns, start_bytes,
                          cudaMemcpyDeviceToHost));
  });

  VerifyStats vs;
  vs.total_elements = static_cast<size_t>(total_nodes) + batch;
  if (cli.verify) {
    int check_batch = (batch < 64) ? batch : 64;
    vs.mode = (check_batch == batch) ? "full" : "sampled_first_64";
    std::vector<int32_t> ref_order(n, -1);
    for (int b = 0; b < check_batch; ++b) {
      int32_t ref_on = 0;
      DFS(n, h_offsets.data(), h_edges.data(), h_starts[b], ref_order.data(),
          &ref_on);
      vs.checked_elements += static_cast<size_t>(ref_on) + 1;
      if (h_order_ns[b] != ref_on) {
        ++vs.mismatch_count;
        double diff = std::fabs(static_cast<double>(h_order_ns[b]) -
                                static_cast<double>(ref_on));
        if (diff > vs.max_abs_err) vs.max_abs_err = diff;
      }
      int32_t cmp_n = (h_order_ns[b] < ref_on) ? h_order_ns[b] : ref_on;
      const int32_t* got = h_orders.data() + static_cast<size_t>(b) * n;
      for (int32_t i = 0; i < cmp_n; ++i) {
        if (got[i] != ref_order[i]) {
          ++vs.mismatch_count;
          double diff = std::fabs(static_cast<double>(got[i]) -
                                  static_cast<double>(ref_order[i]));
          if (diff > vs.max_abs_err) vs.max_abs_err = diff;
        }
      }
    }
    vs.passed = (vs.mismatch_count == 0);
  } else {
    vs.passed = true;
    vs.mode = "skipped";
  }

  CUDA_CHECK(cudaFree(d_offsets));
  CUDA_CHECK(cudaFree(d_edges));
  CUDA_CHECK(cudaFree(d_starts));
  CUDA_CHECK(cudaFree(d_orders));
  CUDA_CHECK(cudaFree(d_order_ns));

  BenchRecord rec;
  rec.case_id = "cw07_dfs";
  rec.suite = "case_world";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "int32";
  rec.uses_tensor_core_expected = false;
  rec.shape_desc = "B=" + std::to_string(batch) + ",V=" + std::to_string(n) +
                   ",E=" + std::to_string(num_edges);
  rec.denom_type = "node";
  rec.denom_count = total_nodes;
  rec.flops = static_cast<double>(batch) * static_cast<double>(n + num_edges);
  rec.bytes_moved = static_cast<double>(
      off_bytes + edge_bytes + start_bytes + ord_bytes + start_bytes);
  rec.grid_dim = std::to_string(blocks);
  rec.block_dim = std::to_string(threads);
  rec.active_sms = active_sms;
  rec.timing = timing;
  rec.verify = vs;
  rec.notes = "batched exact iterative CSR DFS; 1 thread per traversal task";

  emit_bench_result(dev, rec, cli.json_only);
  return (cli.verify && !vs.passed) ? 3 : 0;
}
