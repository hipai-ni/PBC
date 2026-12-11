#ifndef SWD_TSVC_BENCHMARK_CUH
#define SWD_TSVC_BENCHMARK_CUH

#include "tsvc_common.cuh"

#include <array>
#include <cfloat>
#include <climits>
#include <type_traits>

namespace tsvc {

enum class Path { map, scatter, mixed, batch, reduce };
enum class Op { sum, product, maximum, minimum, argmax, argmin };

template <int Fields, unsigned Writes, unsigned Matrices = 0>
struct Config {
  static constexpr int fields = Fields;
  static constexpr unsigned writes = Writes;
  static constexpr unsigned matrices = Matrices;
  static constexpr Path path = Path::map;
  static constexpr Op op = Op::sum;
  static constexpr bool indices = false;
  static constexpr bool scalar = false;
  static constexpr bool status = false;
  static constexpr bool custom_packet = false;
  static constexpr bool custom_smem = false;
  static constexpr bool repeated_smem_reduce = false;
  static constexpr bool single_block_full_reduce = false;
  static constexpr int smem_threads = 0;
  static constexpr int batch_n = 32;
  static constexpr int multiple = 4;
  static constexpr int items_per_term = 1;
  static constexpr int full_n = 1 << 22;

  static int index(int i, int n, int) { return (7 * i + 3) % n; }
  static float initialize(int, int, int, int, float value) { return value; }
};

template <class Case>
struct Arrays {
  float* f[Case::fields > 0 ? Case::fields : 1]{};
  int* index = nullptr;
  float* scalar = nullptr;
  int* status = nullptr;
};

template <class Case>
__host__ __device__ constexpr bool writes(int slot) {
  return (Case::writes & (1u << slot)) != 0;
}

template <class Case>
__host__ __device__ constexpr int length(int slot, int n, int m) {
  return (Case::matrices & (1u << slot)) ? m * m : n;
}

template <class Case>
__host__ __device__ constexpr int shared_words(int n, int m, bool batch) {
  int words = 0;
  for (int slot = 0; slot < Case::fields; ++slot) {
    const int count = length<Case>(slot, n, m) + (batch ? 1 : 0);
    words += count * (writes<Case>(slot) ? 2 : 1);
  }
  return words;
}

template <class Case>
__host__ __device__ constexpr int smem_n() {
  if constexpr (Case::matrices != 0) return 64;
  int n = 4096;
  const int limit = 10240 - (Case::path == Path::reduce ? 64 : 0);
  while (shared_words<Case>(n, 32, false) + (Case::indices ? n : 0) > limit)
    n /= 2;
  return n - n % Case::multiple;
}

template <class Case>
__host__ __device__ constexpr int points(int n, int m) {
  return Case::matrices ? m * m : n;
}

template <class Case>
__device__ __forceinline__ void place(float* storage, int n, int m,
                                      Arrays<Case>& in, Arrays<Case>& out) {
  for (int slot = 0; slot < Case::fields; ++slot) {
    const int count = length<Case>(slot, n, m);
    in.f[slot] = storage;
    storage += count;
    if (writes<Case>(slot)) {
      out.f[slot] = storage;
      storage += count;
    }
  }
}

__device__ __forceinline__ void copy_float4(float* dst, const float* src,
                                            int count) {
  auto* d = reinterpret_cast<float4*>(dst);
  const auto* s = reinterpret_cast<const float4*>(src);
  for (int i = threadIdx.x; i < count / 4; i += blockDim.x) d[i] = s[i];
}

__device__ __forceinline__ float4 load_packet(const float* src, int i4) {
  return reinterpret_cast<const float4*>(src)[i4];
}

__device__ __forceinline__ void store_packet(float* dst, int i4, float4 value) {
  reinterpret_cast<float4*>(dst)[i4] = value;
}

template <class Case>
__device__ __forceinline__ void stage(Arrays<Case> dst, Arrays<Case> src,
                                      int n, int m, bool output) {
  for (int slot = 0; slot < Case::fields; ++slot) {
    if (!output || writes<Case>(slot)) {
      copy_float4(dst.f[slot], src.f[slot], length<Case>(slot, n, m));
    }
  }
  if constexpr (Case::indices) {
    if (!output) {
      for (int i = threadIdx.x; i < n; i += blockDim.x)
        dst.index[i] = src.index[i];
    }
  }
}

// Each active thread owns four consecutive elements. An input snapshot is
// separate from all writes, including updates that are in place in the C API.
template <class Case>
__device__ __forceinline__ void map_packet(Arrays<Case> in, Arrays<Case> out,
                                           int i4, int n, int m) {
  float lanes[4][Case::fields];
#pragma unroll
  for (int slot = 0; slot < Case::fields; ++slot) {
    const float4 v = reinterpret_cast<const float4*>(in.f[slot])[i4];
    lanes[0][slot] = v.x;
    lanes[1][slot] = v.y;
    lanes[2][slot] = v.z;
    lanes[3][slot] = v.w;
  }
#pragma unroll
  for (int lane = 0; lane < 4; ++lane)
    Case::element(in, lanes[lane], 4 * i4 + lane, n, m);
#pragma unroll
  for (int slot = 0; slot < Case::fields; ++slot) {
    if (writes<Case>(slot)) {
      reinterpret_cast<float4*>(out.f[slot])[i4] =
          make_float4(lanes[0][slot], lanes[1][slot],
                      lanes[2][slot], lanes[3][slot]);
    }
  }
}

template <class Case>
__device__ __forceinline__ void map_work(Arrays<Case> in, Arrays<Case> out,
                                         int first, int stride, int n, int m) {
  if constexpr (Case::path == Path::map) {
    for (int i4 = first; i4 < points<Case>(n, m) / 4; i4 += stride) {
      if constexpr (Case::custom_packet) Case::packet(in, out, i4, n, m);
      else map_packet<Case>(in, out, i4, n, m);
    }
  } else {
    for (int i = first; i < points<Case>(n, m); i += stride)
      Case::element(in, out, i, n, m);
  }
}

template <class Case>
__global__ void map_full(Arrays<Case> in, Arrays<Case> out, int n, int m,
                         uint32_t* sm_hits) {
  bench_record_sm(sm_hits);
  map_work<Case>(in, out, blockIdx.x * blockDim.x + threadIdx.x,
                 blockDim.x * gridDim.x, n, m);
}

template <class Case>
__global__ void map_smem(Arrays<Case> in, Arrays<Case> out, int reps,
                         uint64_t* cycles) {
  constexpr int n = smem_n<Case>();
  constexpr int m = 32;
  constexpr int words = shared_words<Case>(n, m, false);
  alignas(16) __shared__ float storage[words];
  alignas(16) __shared__ int indices[Case::indices ? n : 1];
  Arrays<Case> tile_in, tile_out;
  place<Case>(storage, n, m, tile_in, tile_out);
  tile_in.index = indices;
  stage<Case>(tile_in, in, n, m, false);
  __syncthreads();
  uint64_t start = 0;
  if (threadIdx.x == 0) start = clock64();
  __syncthreads();
#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    map_work<Case>(tile_in, tile_out, threadIdx.x, blockDim.x, n, m);
    asm volatile("" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) *cycles = clock64() - start;
  stage<Case>(out, tile_out, n, m, true);
}

template <class Case>
__global__ void map_special_smem(Arrays<Case> in, Arrays<Case> out, int reps,
                                 uint64_t* cycles) {
  Case::shared_map(in, out, reps, cycles);
}

template <class Case>
__host__ __device__ constexpr int samples_per_block() {
  const int words = shared_words<Case>(Case::batch_n, 16, true);
  const int available = words ? 10240 / words : 128;
  return available < 128 ? available : 128;
}

// One lane executes the original ordered computation for each independent
// instance. Consecutive instances are padded by one float in shared memory.
// Global transfers are cooperative and both tiers use shared work storage.
template <class Case>
__global__ void batch_kernel(Arrays<Case> in, Arrays<Case> out, int n, int m,
                             int reps, uint64_t* cycles, uint32_t* sm_hits) {
  constexpr int samples = samples_per_block<Case>();
  constexpr int words = samples * shared_words<Case>(Case::batch_n, 16, true);
  alignas(16) __shared__ float storage[words > 0 ? words : 1];
  const int tid = threadIdx.x;
  const int first = blockIdx.x * samples;
  bench_record_sm(sm_hits);
  Arrays<Case> initial, work;
  int offset = 0;
  for (int slot = 0; slot < Case::fields; ++slot) {
    const int count = length<Case>(slot, n, m);
    float* base = storage + offset;
    for (int i = tid; i < samples * count; i += blockDim.x)
      base[i / count * (count + 1) + i % count] = in.f[slot][first * count + i];
    if (tid < samples) initial.f[slot] = base + tid * (count + 1);
    offset += samples * (count + 1);
    if (writes<Case>(slot)) {
      if (tid < samples) work.f[slot] = storage + offset + tid * (count + 1);
      offset += samples * (count + 1);
    } else {
      work.f[slot] = initial.f[slot];
    }
  }
  __syncthreads();
  uint64_t start = 0;
  if (tid == 0 && cycles) start = clock64();
  if (cycles) __syncthreads();

  float value = 0.0f;
  int status = 0;
  if (tid < samples) {
#pragma unroll 1
    for (int rep = 0; rep < reps; ++rep) {
      for (int slot = 0; slot < Case::fields; ++slot) {
        if (writes<Case>(slot)) {
          const int count = length<Case>(slot, n, m);
          for (int i = 0; i < count; ++i) work.f[slot][i] = initial.f[slot][i];
        }
      }
      value = Case::ordered(work, n, m, status);
      asm volatile("" ::: "memory");
    }
  }
  __syncthreads();
  if (tid == 0 && cycles) *cycles = clock64() - start;
  if (tid < samples) {
    if constexpr (Case::scalar) out.scalar[first + tid] = value;
    if constexpr (Case::status) out.status[first + tid] = status;
  }
  offset = 0;
  for (int slot = 0; slot < Case::fields; ++slot) {
    const int count = length<Case>(slot, n, m);
    offset += samples * (count + 1);
    if (writes<Case>(slot)) {
      const float* base = storage + offset;
      for (int i = tid; i < samples * count; i += blockDim.x)
        out.f[slot][first * count + i] = base[i / count * (count + 1) + i % count];
      offset += samples * (count + 1);
    }
  }
}

struct Candidate {
  float value;
  int index;
};

template <Op op>
using Partial = std::conditional_t<op == Op::argmax || op == Op::argmin,
                                   Candidate, float>;

template <Op op>
__device__ __forceinline__ Partial<op> identity() {
  if constexpr (op == Op::sum) return 0.0f;
  if constexpr (op == Op::product) return 1.0f;
  if constexpr (op == Op::maximum) return -FLT_MAX;
  if constexpr (op == Op::minimum) return FLT_MAX;
  if constexpr (op == Op::argmax) return {-FLT_MAX, INT_MAX};
  if constexpr (op == Op::argmin) return {FLT_MAX, INT_MAX};
}

template <Op op>
__device__ __forceinline__ Partial<op> combine(Partial<op> a, Partial<op> b) {
  if constexpr (op == Op::sum) return a + b;
  if constexpr (op == Op::product) return a * b;
  if constexpr (op == Op::maximum) return a > b ? a : b;
  if constexpr (op == Op::minimum) return a < b ? a : b;
  if constexpr (op == Op::argmax || op == Op::argmin) {
    const bool better = op == Op::argmax ? b.value > a.value : b.value < a.value;
    const bool earlier = (b.value == a.value) & (b.index < a.index);
    const bool take = better | earlier;
    return {take ? b.value : a.value, take ? b.index : a.index};
  }
}

template <Op op>
__device__ __forceinline__ Partial<op> warp_fold(Partial<op> x) {
  if constexpr (op == Op::sum) return tsvc_warp_sum(x);
  if constexpr (op == Op::product) return tsvc_warp_prod(x);
  if constexpr (op == Op::maximum) return tsvc_warp_max(x);
  if constexpr (op == Op::minimum) return tsvc_warp_min(x);
  if constexpr (op == Op::argmax || op == Op::argmin) {
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
      const Candidate other{__shfl_down_sync(0xffffffffu, x.value, delta),
                            __shfl_down_sync(0xffffffffu, x.index, delta)};
      x = combine<op>(x, other);
    }
    return x;
  }
}

template <Op op>
__device__ __forceinline__ Partial<op> block_fold(Partial<op> x,
                                                  Partial<op>* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  x = warp_fold<op>(x);
  if (blockDim.x == 32) return x;
  if (lane == 0) shared[warp] = x;
  __syncthreads();
  if (warp == 0) {
    x = lane < static_cast<int>(blockDim.x) / 32 ? shared[lane] : identity<op>();
    x = warp_fold<op>(x);
  }
  return x;
}

template <class Case>
__device__ __forceinline__ void finish(Arrays<Case> in, Arrays<Case> out,
                                       Partial<Case::op> value, int n, int m) {
  if constexpr (Case::status) {
    out.scalar[0] = Case::finish(in, value, n, m, *out.status);
  } else {
    out.scalar[0] = value;
  }
}

template <class Case>
__device__ __forceinline__ Partial<Case::op> local_fold(
    Arrays<Case> in, Arrays<Case> out, int first, int stride, int n, int m) {
  auto value = identity<Case::op>();
  for (int i = first; i < Case::domain(n, m); i += stride)
    value = combine<Case::op>(value, Case::term(in, out, i, n, m));
  return value;
}

template <class Case>
__global__ void reduce_smem(Arrays<Case> in, Arrays<Case> out, int reps,
                            uint64_t* cycles) {
  constexpr int n = smem_n<Case>();
  constexpr int m = 32;
  alignas(16) __shared__ float storage[shared_words<Case>(n, m, false)];
  alignas(16) __shared__ int indices[Case::indices ? n : 1];
  __shared__ Partial<Case::op> shared[32];
  Arrays<Case> tile_in, tile_out;
  place<Case>(storage, n, m, tile_in, tile_out);
  tile_in.index = indices;
  stage<Case>(tile_in, in, n, m, false);
  __syncthreads();
  uint64_t start = 0;
  if (threadIdx.x == 0) start = clock64();
  __syncthreads();
  auto x = identity<Case::op>();
#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    x = local_fold<Case>(tile_in, tile_out, threadIdx.x, blockDim.x, n, m);
    x = block_fold<Case::op>(x, shared);
    asm volatile("" ::: "memory");
    if (blockDim.x > 32) __syncthreads();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *cycles = clock64() - start;
    finish<Case>(tile_in, out, x, n, m);
  }
  stage<Case>(out, tile_out, n, m, true);
}

template <class Case>
__global__ void reduce_smem_warp_partials(Arrays<Case> in, Arrays<Case> out,
                                          uint64_t* cycles) {
  constexpr int n = smem_n<Case>();
  constexpr int m = 32;
  constexpr int reps = 64;
  constexpr int warps = 4;
  constexpr int words = shared_words<Case>(n, m, false);
  static_assert((words + (Case::indices ? n : 0)) * sizeof(float) +
                    reps * warps * sizeof(Partial<Case::op>) <= 40 * 1024);
  alignas(16) __shared__ float storage[words];
  alignas(16) __shared__ int indices[Case::indices ? n : 1];
  __shared__ Partial<Case::op> partials[reps][warps];
  Arrays<Case> tile_in, tile_out;
  place<Case>(storage, n, m, tile_in, tile_out);
  tile_in.index = indices;
  stage<Case>(tile_in, in, n, m, false);
  __syncthreads();
  const int tid = threadIdx.x;
  uint64_t start = 0;
  if (tid == 0) start = clock64();
  __syncthreads();
#pragma unroll 1
  for (int rep = 0; rep < reps; ++rep) {
    const auto partial = warp_fold<Case::op>(
        local_fold<Case>(tile_in, tile_out, tid, blockDim.x, n, m));
    if ((tid & 31) == 0) partials[rep][tid >> 5] = partial;
    asm volatile("" ::: "memory");
  }
  __syncthreads();
  auto result = identity<Case::op>();
  if (tid < reps) {
#pragma unroll
    for (int warp = 0; warp < warps; ++warp)
      result = combine<Case::op>(result, partials[tid][warp]);
  }
  __syncthreads();
  if (tid == 0) *cycles = clock64() - start;
  if (tid < reps) {
    Arrays<Case> rep_out = out;
    rep_out.scalar += tid;
    if constexpr (Case::status) rep_out.status += tid;
    finish<Case>(tile_in, rep_out, result, n, m);
  }
  stage<Case>(out, tile_out, n, m, true);
}

template <class Case>
__global__ void reduce_full(Arrays<Case> in, Arrays<Case> out, int n, int m,
                            Partial<Case::op>* partials, uint32_t* hits) {
  bench_record_sm(hits);
  __shared__ Partial<Case::op> shared[32];
  auto x = local_fold<Case>(in, out, blockIdx.x * blockDim.x + threadIdx.x,
                            blockDim.x * gridDim.x, n, m);
  x = block_fold<Case::op>(x, shared);
  if (threadIdx.x == 0) {
    if constexpr (Case::single_block_full_reduce) finish<Case>(in, out, x, n, m);
    else partials[blockIdx.x] = x;
  }
}

template <class Case>
__global__ void reduce_finalize(Arrays<Case> in, Arrays<Case> out, int n, int m,
                                const Partial<Case::op>* partials, int count) {
  __shared__ Partial<Case::op> shared[32];
  auto x = identity<Case::op>();
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    x = combine<Case::op>(x, partials[i]);
  x = block_fold<Case::op>(x, shared);
  if (threadIdx.x == 0) finish<Case>(in, out, x, n, m);
}

inline void accumulate_verify(VerifyStats& total, const VerifyStats& next) {
  total.passed = total.passed && next.passed;
  total.total_elements += next.total_elements;
  total.checked_elements += next.checked_elements;
  total.mismatch_count += next.mismatch_count;
  total.max_abs_err = std::max(total.max_abs_err, next.max_abs_err);
  total.max_rel_err = std::max(total.max_rel_err, next.max_rel_err);
}

template <class Case>
int benchmark(const char* id, int argc, char** argv) {
  CommonCli cli;
  for (int i = 1; i < argc; ++i) {
    if (!parse_common_flag(argc, argv, i, cli)) {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  constexpr bool batch = Case::path == Path::batch;
  constexpr bool reduce = Case::path == Path::reduce;
  const bool smem = cli.tier == "smem";
  if ((!smem && cli.tier != "full") || !cli.verify || cli.impl != "cuda_core") {
    std::fprintf(stderr, "%s requires smem/full, cuda_core and verification\n", id);
    return 1;
  }
  const auto dev = query_gpu_device(cli.device);
  const int m = batch ? 16 : (smem ? 32 : 1024);
  const int n = batch ? Case::batch_n :
      (smem ? smem_n<Case>() :
       (Case::matrices ? 2 * m : Case::full_n - Case::full_n % Case::multiple));
  int items = points<Case>(n, m);
  if constexpr (Case::path == Path::reduce) items = Case::domain(n, m);
  int default_threads = batch ? 128 : (smem ? (reduce ? 128 : 256) : 256);
  if (smem && Case::smem_threads > 0) default_threads = Case::smem_threads;
  const int threads = cli.block_size > 0 ? cli.block_size : default_threads;
  if (threads > 1024 || (reduce && threads % 32 != 0) ||
      (batch && threads < samples_per_block<Case>())) {
    std::fprintf(stderr, "Unsupported block size %d for %s\n", threads, id);
    return 1;
  }
  int blocks = 1;
  if (!smem) {
    const int work_per_thread = Case::path == Path::map ? 4 : 1;
    blocks = batch ? dev.total_sms * 24 :
        std::min(dev.total_sms * 16,
                 (items + threads * work_per_thread - 1) / (threads * work_per_thread));
    if constexpr (Case::single_block_full_reduce) blocks = 1;
    if (cli.grid_cap > 0) blocks = std::min(blocks, cli.grid_cap);
  }
  const int instances = batch ? blocks * samples_per_block<Case>() : 1;
  const int reps = smem ? 64 : 1;
  const bool collect_reps = Case::repeated_smem_reduce && smem && threads == 128;
  const int result_count = collect_reps ? reps : instances;
  std::array<std::vector<float>, Case::fields> host;
  std::vector<int> indices;
  Arrays<Case> in, out, ref;
  size_t payload_bytes = 0;
  double h2d = 0.0;
  for (int slot = 0; slot < Case::fields; ++slot) {
    const int count = length<Case>(slot, n, m);
    auto& values = host[slot];
    values.resize(static_cast<size_t>(instances) * count);
    const bool matrix = (Case::matrices & (1u << slot)) != 0;
    if (matrix) tsvc_init_2d(values, slot + 1, slot + 1);
    else tsvc_init_1d(values, slot + 1, slot + 1);
    for (size_t i = 0; i < values.size(); ++i) {
      const float value = batch ? values[i] * 0.125f : values[i];
      values[i] = Case::initialize(slot, static_cast<int>(i), n, m, value);
    }
    const size_t bytes = values.size() * sizeof(float);
    payload_bytes += bytes * (writes<Case>(slot) ? 2 : 1);
    CUDA_CHECK(cudaMalloc(&in.f[slot], bytes));
    if (writes<Case>(slot)) CUDA_CHECK(cudaMalloc(&out.f[slot], bytes));
    h2d += measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(in.f[slot], values.data(), bytes, cudaMemcpyHostToDevice));
    });
  }
  if constexpr (Case::indices) {
    indices.resize(n);
    for (int i = 0; i < n; ++i) indices[i] = Case::index(i, n, m);
    const size_t bytes = n * sizeof(int);
    payload_bytes += bytes;
    CUDA_CHECK(cudaMalloc(&in.index, bytes));
    h2d += measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(in.index, indices.data(), bytes, cudaMemcpyHostToDevice));
    });
    ref.index = indices.data();
  }
  if constexpr (Case::scalar) CUDA_CHECK(cudaMalloc(&out.scalar, result_count * sizeof(float)));
  if constexpr (Case::status) CUDA_CHECK(cudaMalloc(&out.status, result_count * sizeof(int)));
  uint64_t* cycles = nullptr;
  Partial<Case::op>* partials = nullptr;
  if (smem) CUDA_CHECK(cudaMalloc(&cycles, sizeof(*cycles)));
  if (reduce && !smem && !Case::single_block_full_reduce)
    CUDA_CHECK(cudaMalloc(&partials, blocks * sizeof(*partials)));

  auto launch = [&](uint32_t* hits) {
    if constexpr (Case::path == Path::batch) {
      batch_kernel<Case><<<blocks, threads>>>(in, out, n, m, reps, cycles, hits);
    } else if constexpr (Case::path == Path::reduce) {
      if (smem) {
        if constexpr (Case::repeated_smem_reduce) {
          if (collect_reps) {
            reduce_smem_warp_partials<Case><<<1, threads>>>(in, out, cycles);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
        reduce_smem<Case><<<1, threads>>>(in, out, reps, cycles);
      } else {
        reduce_full<Case><<<blocks, threads>>>(in, out, n, m, partials, hits);
        if constexpr (!Case::single_block_full_reduce) {
          CUDA_CHECK(cudaGetLastError());
          reduce_finalize<Case><<<1, 256>>>(in, out, n, m, partials, blocks);
        }
      }
    } else {
      if (smem) {
        if constexpr (Case::custom_smem)
          map_special_smem<Case><<<1, threads>>>(in, out, reps, cycles);
        else
          map_smem<Case><<<1, threads>>>(in, out, reps, cycles);
      } else {
        map_full<Case><<<blocks, threads>>>(in, out, n, m, hits);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  };
  TimingStats timing;
  double hardware_cycles = 0.0;
  int active = 1;
  if (smem) {
    timing = tsvc_measure_smem([&]() { launch(nullptr); }, cycles,
                               cli.warmup, cli.iters, hardware_cycles);
  } else {
    SmProbeBuffer probe;
    probe.init(dev.total_sms);
    launch(probe.d_hits);
    CUDA_CHECK(cudaDeviceSynchronize());
    active = probe.count_active_sms(dev.total_sms);
    probe.destroy();
    timing = measure_kernel_us([&]() { launch(nullptr); }, cli.warmup, cli.iters);
  }
  timing.h2d_us = h2d;

  std::vector<float> expected_scalar(Case::scalar ? result_count : 0);
  std::vector<int> expected_status(Case::status ? result_count : 0);
  for (int sample = 0; sample < instances; ++sample) {
    for (int slot = 0; slot < Case::fields; ++slot)
      ref.f[slot] = host[slot].data() + sample * length<Case>(slot, n, m);
    int status = 0;
    const float value = Case::golden(ref, n, m, status);
    if constexpr (Case::scalar) expected_scalar[sample] = value;
    if constexpr (Case::status) expected_status[sample] = status;
  }
  if (collect_reps) {
    if constexpr (Case::scalar)
      std::fill(expected_scalar.begin(), expected_scalar.end(), expected_scalar.front());
    if constexpr (Case::status)
      std::fill(expected_status.begin(), expected_status.end(), expected_status.front());
  }

  VerifyStats verify{};
  verify.passed = true;
  verify.mode = "fp32_tol";
  auto compare_float = [&](const std::vector<float>& expected, const float* device) {
    std::vector<float> got(expected.size());
    timing.d2h_us += measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(got.data(), device, got.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
    });
    accumulate_verify(verify, tsvc_verify_fp32(got.data(), expected.data(), got.size()));
  };
  for (int slot = 0; slot < Case::fields; ++slot) {
    if (writes<Case>(slot)) compare_float(host[slot], out.f[slot]);
  }
  if constexpr (Case::scalar) compare_float(expected_scalar, out.scalar);
  if constexpr (Case::status) {
    std::vector<int> got(result_count);
    timing.d2h_us += measure_once_us([&]() {
      CUDA_CHECK(cudaMemcpy(got.data(), out.status, got.size() * sizeof(int),
                            cudaMemcpyDeviceToHost));
    });
    for (int i = 0; i < result_count; ++i)
      if (got[i] != expected_status[i]) ++verify.mismatch_count;
    verify.checked_elements += result_count;
    verify.total_elements += result_count;
    verify.passed = verify.passed && verify.mismatch_count == 0;
    verify.mode = "fp32_tol+int_exact";
  }

  BenchRecord rec;
  rec.case_id = id;
  rec.suite = "tsvc";
  rec.tier = cli.tier;
  rec.impl = cli.impl;
  rec.precision = "fp32";
  rec.shape_desc = (Case::matrices ? "M=" + std::to_string(m) :
                                   "N=" + std::to_string(n));
  if (batch) rec.shape_desc += ",batch=" + std::to_string(instances);
  if (smem) rec.shape_desc += ",reps=" + std::to_string(reps);
  rec.denom_type = "input";
  rec.denom_count = static_cast<uint64_t>(items) * Case::items_per_term *
                    reps * instances;
  rec.bytes_moved = smem ? 0.0 : static_cast<double>(payload_bytes);
  rec.grid_dim = std::to_string(blocks) + "x1x1";
  rec.block_dim = std::to_string(threads) + "x1x1";
  rec.active_sms = active;
  rec.smem_hw_cycles = hardware_cycles;
  rec.timing = timing;
  rec.verify = verify;
  rec.notes = batch ? "ordered batches, padded shared storage" :
      (reduce ? "wave32 shuffle and block reduction" :
       (Case::path == Path::map ? "float4 map and grid stride" :
                                  "scalar addresses and grid stride"));
  if (collect_reps) rec.notes = "wave32 partials + batched block merge for all 64 repetitions";
  emit_bench_result(dev, rec, cli.json_only);
  for (int slot = 0; slot < Case::fields; ++slot) {
    CUDA_CHECK(cudaFree(in.f[slot]));
    if (writes<Case>(slot)) CUDA_CHECK(cudaFree(out.f[slot]));
  }
  if constexpr (Case::indices) CUDA_CHECK(cudaFree(in.index));
  if constexpr (Case::scalar) CUDA_CHECK(cudaFree(out.scalar));
  if constexpr (Case::status) CUDA_CHECK(cudaFree(out.status));
  if (cycles) CUDA_CHECK(cudaFree(cycles));
  if (partials) CUDA_CHECK(cudaFree(partials));
  return verify.passed ? 0 : 1;
}

}  // namespace tsvc

#endif  // SWD_TSVC_BENCHMARK_CUH
