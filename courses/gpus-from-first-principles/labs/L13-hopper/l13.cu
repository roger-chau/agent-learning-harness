// Lab 13: Hopper on a rented H100 (compute capability 9.0).
//
//   A. The Tensor Memory Accelerator: a persistent kernel that scales a matrix tile by tile, its tiles moved
//      by TMA loads that complete on transaction barriers and by TMA stores. One stage is given; an S-stage
//      ring is yours (Chapters 13.1 and 13.2).
//   B. Thread block clusters: a 32,768-bin histogram spread over the shared memory of a 4-block cluster
//      through distributed shared memory, against a private 128 KB copy per block (Chapter 13.1).
//   C. The tensor cores behind cuBLAS: an FP16 GEMM timed here and read in Nsight Compute (Chapter 13.2).
#include "gw.h"

#include <cooperative_groups.h>
#include <cublas_v2.h>
#include <cuda.h>  // CUtensorMap and cuTensorMapEncodeTiled (link with -lcuda)
#include <cuda/barrier>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <random>

namespace cg = cooperative_groups;
namespace cde = cuda::device::experimental;
using barrier = cuda::barrier<cuda::thread_scope_block>;

#define CUBLAS_CHECK(call)                                                         \
  do {                                                                             \
    cublasStatus_t s__ = (call);                                                   \
    if (s__ != CUBLAS_STATUS_SUCCESS) {                                            \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s__), __FILE__, __LINE__); \
      std::exit(2);                                                                \
    }                                                                              \
  } while (0)

// ---------------------------------------------------------------------------------------
// A. TMA. The matrix is H x W floats; a tile is BH x BW floats (4 KB). Tile t covers columns
// (t % tiles_x) * BW … and rows (t / tiles_x) * BH …; block b handles tiles b, b + gridDim.x, ….
// ---------------------------------------------------------------------------------------
constexpr int BW = 64, BH = 16, TILE_BYTES = BW * BH * 4;

__device__ __forceinline__ int tile_x(int t, int tiles_x) { return (t % tiles_x) * BW; }
__device__ __forceinline__ int tile_y(int t, int tiles_x) { return (t / tiles_x) * BH; }

// Given: one stage. Load, wait, scale in shared memory, store, and wait for the store to finish reading
// shared memory before the next load reuses it. Every tile's load latency is exposed.
__global__ void tma_scale_1stage(const __grid_constant__ CUtensorMap in_map, const __grid_constant__ CUtensorMap out_map,
                                 int tiles_x, int tiles, float alpha) {
  __shared__ alignas(128) float buf[BH][BW];
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar;
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    cde::fence_proxy_async_shared_cta();  // make the initialised barrier visible to the async (TMA) proxy
  }
  __syncthreads();
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    barrier::arrival_token tok;
    if (threadIdx.x == 0) {
      cde::cp_async_bulk_tensor_2d_global_to_shared(&buf, &in_map, tile_x(t, tiles_x), tile_y(t, tiles_x), bar);
      tok = cuda::device::barrier_arrive_tx(bar, 1, TILE_BYTES);  // arrive, and expect TILE_BYTES to land
    } else {
      tok = bar.arrive();
    }
    bar.wait(std::move(tok));
    for (int i = threadIdx.x; i < BH * BW; i += blockDim.x) (&buf[0][0])[i] *= alpha;
    cde::fence_proxy_async_shared_cta();  // our shared-memory writes must be visible to the TMA store
    __syncthreads();
    if (threadIdx.x == 0) {
      cde::cp_async_bulk_tensor_2d_shared_to_global(&out_map, tile_x(t, tiles_x), tile_y(t, tiles_x), &buf);
      cde::cp_async_bulk_commit_group();
      cde::cp_async_bulk_wait_group_read<0>();  // the store has finished reading buf
    }
    __syncthreads();
  }
}

// Yours: an S-stage ring. The block's k-th tile, t = blockIdx.x + k * gridDim.x, lives in buffer k % S,
// and bar[k % S] completes when it has landed. Keep one arrival token per buffer in tok[].
//   Prologue: start the loads of the block's first S - 1 tiles (those it has). For each, thread 0 issues
//   the load and arrives with barrier_arrive_tx; every other thread arrives on the same barrier.
//   Iteration k:
//     1. If the block has a tile k + S - 1, start its load into buffer (k + S - 1) % S. That buffer last
//        held tile k - 1, so thread 0 first waits until the store of tile k - 1 has finished reading it
//        (cp_async_bulk_wait_group_read<0>).
//     2. Wait for tile k on its barrier, with its token.
//     3. Scale it, fence_proxy_async_shared_cta, __syncthreads.
//     4. Thread 0 issues the TMA store of tile k and commits it. Don't wait for it here.
//   Finally, thread 0 waits until every store has finished reading shared memory.
template <int S>
__global__ void tma_scale_ring(const __grid_constant__ CUtensorMap in_map, const __grid_constant__ CUtensorMap out_map,
                               int tiles_x, int tiles, float alpha) {
  static_assert(S >= 2, "a ring needs at least two buffers");
  __shared__ alignas(128) float buf[S][BH][BW];
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar[S];
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; s++) init(&bar[s], blockDim.x);
    cde::fence_proxy_async_shared_cta();
  }
  __syncthreads();
  const int count = int(blockIdx.x) < tiles ? (tiles - 1 - int(blockIdx.x)) / int(gridDim.x) + 1 : 0;  // this block's tiles
  barrier::arrival_token tok[S];
  // TODO(A)
}

// Given: the bandwidth reference, a vectorised grid-stride scale with ordinary loads and stores.
__global__ void ldst_scale(const float4* __restrict__ in, float4* __restrict__ out, size_t n4, float alpha) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x) {
    float4 v = in[i];
    out[i] = make_float4(v.x * alpha, v.y * alpha, v.z * alpha, v.w * alpha);
  }
}

// ---------------------------------------------------------------------------------------
// B. Clusters. Each 4-block cluster holds one 16,384-bin histogram, 4,096 bins in each block's shared
// memory. Block r of the cluster owns bins r * PER … r * PER + PER − 1.
// ---------------------------------------------------------------------------------------
constexpr int CLUSTER = 4, BINS = 32768, PER = BINS / CLUSTER;  // 128 KB of counters, 32 KB in each block

__global__ void __cluster_dims__(CLUSTER, 1, 1) hist_cluster(const int* __restrict__ data, int n, unsigned* __restrict__ hist) {
  __shared__ unsigned part[PER];
  cg::cluster_group cluster = cg::this_cluster();
  for (int i = threadIdx.x; i < PER; i += blockDim.x) part[i] = 0;
  cluster.sync();  // every block's part[] is zero, and every block is running, before anyone adds into it
  // TODO(B): for every element of data in this thread's grid-stride share, find the block that owns its
  // bin (bin / PER) and the offset there (bin % PER), get that block's part[] with
  // cluster.map_shared_rank(part, owner), and atomicAdd 1 into it.
  cluster.sync();  // every add has landed, and no block exits while others still write to it
  const unsigned rank = cluster.block_rank();
  for (int i = threadIdx.x; i < PER; i += blockDim.x)
    if (part[i]) atomicAdd(&hist[rank * PER + i], part[i]);
}

// Given: the alternative, a private copy of all 32,768 bins (128 KB of dynamic shared memory) per block.
__global__ void hist_private(const int* __restrict__ data, int n, unsigned* __restrict__ hist) {
  extern __shared__ unsigned bins[];
  for (int i = threadIdx.x; i < BINS; i += blockDim.x) bins[i] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(&bins[data[i]], 1u);
  __syncthreads();
  for (int i = threadIdx.x; i < BINS; i += blockDim.x)
    if (bins[i]) atomicAdd(&hist[i], bins[i]);
}

// ---------------------------------------------------------------------------------------

static CUtensorMap make_map(float* base, uint64_t W, uint64_t H) {
  CUtensorMap map{};
  cuuint64_t dims[2] = {W, H};                       // innermost first
  cuuint64_t strides[1] = {W * sizeof(float)};       // bytes between rows; a multiple of 16
  cuuint32_t box[2] = {BW, BH};
  cuuint32_t elem_strides[2] = {1, 1};
  CUresult res = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, base, dims, strides, box, elem_strides,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (res != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled failed (%d)\n", int(res));
    std::exit(2);
  }
  return map;
}

int main() {
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L13");
  if (dev.major < 9) {
    std::printf("\nThis lab needs a Hopper GPU or later (compute capability 9.0, such as an H100): build with ARCH=sm_90.\n");
    r.check("running on compute capability 9.0 or later", false);
    r.write(dev);
    return 1;
  }

  // ---- A ----
  {
    const int W = 8192, H = 8192, tiles_x = W / BW, tiles = tiles_x * (H / BH);
    const size_t n = size_t(W) * H, bytes = n * 4;
    std::printf("\nA. Scale a %d x %d float matrix (%zu MB in, %zu MB out): %d tiles of %d KB, one block per SM\n", W, H,
                bytes >> 20, bytes >> 20, tiles, TILE_BYTES >> 10);
    std::vector<float> h(n), got(n);
    for (size_t i = 0; i < n; i++) h[i] = float(int(uint32_t(i) * 2654435761u >> 20) - 2048);
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, bytes));
    CUDA_CHECK(cudaMalloc(&out, bytes));
    CUDA_CHECK(cudaMemcpy(in, h.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(out, 0, bytes));
    CUtensorMap in_map = make_map(in, W, H), out_map = make_map(out, W, H);
    auto check = [&](const char* what) {
      CUDA_CHECK(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost));
      bool ok = true;
      for (size_t i = 0; i < n && ok; i++) ok = got[i] == 2.f * h[i];
      r.check(what, ok);
      CUDA_CHECK(cudaMemset(out, 0, bytes));
      return ok;
    };
    const int blocks = dev.sms;  // persistent: one block per SM, so what is in flight per block is what is in flight per SM
    auto ldst = [&] { ldst_scale<<<4 * dev.sms, 256>>>((const float4*)in, (float4*)out, n / 4, 2.f); };
    auto one = [&] { tma_scale_1stage<<<blocks, 128>>>(in_map, out_map, tiles_x, tiles, 2.f); };
    auto ring2 = [&] { tma_scale_ring<2><<<blocks, 128>>>(in_map, out_map, tiles_x, tiles, 2.f); };
    auto ring4 = [&] { tma_scale_ring<4><<<blocks, 128>>>(in_map, out_map, tiles_x, tiles, 2.f); };
    auto ring8 = [&] { tma_scale_ring<8><<<blocks, 128>>>(in_map, out_map, tiles_x, tiles, 2.f); };
    ldst(); CUDA_CHECK_LAUNCH(); check("LD/ST scale is correct");
    one(); CUDA_CHECK_LAUNCH(); check("one-stage TMA scale is correct");
    bool ok_ring = true;
    ring2(); CUDA_CHECK_LAUNCH(); ok_ring &= check("2-stage ring is correct");
    ring4(); CUDA_CHECK_LAUNCH(); ok_ring &= check("4-stage ring is correct");
    ring8(); CUDA_CHECK_LAUNCH(); ok_ring &= check("8-stage ring is correct");
    const double moved = 2.0 * bytes;
    auto pct = [&](float ms) { return 100 * gw::gbs(moved, ms) / dev.peak_gbs; };
    const float t_ldst = gw::time_kernel(ldst), t_one = gw::time_kernel(one);
    r.metric("ldst_pct_peak", pct(t_ldst), "% of peak bandwidth (LD/ST reference)");
    r.metric("tma1_pct_peak", pct(t_one), "% of peak bandwidth (one stage, at most 4 KB of loads in flight per SM)");
    if (ok_ring) {
      const float t2 = gw::time_kernel(ring2), t4 = gw::time_kernel(ring4), t8 = gw::time_kernel(ring8);
      r.metric("ring2_pct_peak", pct(t2), "% of peak bandwidth (2 stages, at most 8 KB in flight per SM)");
      r.metric("ring4_pct_peak", pct(t4), "% of peak bandwidth (4 stages, at most 16 KB)");
      r.metric("ring8_pct_peak", pct(t8), "% of peak bandwidth (8 stages, at most 32 KB)");
      const float best = std::min(t2, std::min(t4, t8));
      r.metric("ring_speedup", t_one / best, "x, best ring over one stage");
      r.metric("ring_vs_ldst", t_ldst / best, "x, best ring over the LD/ST reference");
    }
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
  }

  // ---- B ----
  {
    const int n = 1 << 26;
    std::printf("\nB. Histogram of %d values into %d bins (%d KB of counters)\n", n, BINS, BINS * 4 / 1024);
    std::vector<int> h(n);
    std::mt19937 rng(13);
    for (int i = 0; i < n; i++) h[i] = int(rng() % BINS);
    std::vector<unsigned> want(BINS, 0), got(BINS);
    for (int v : h) want[v]++;
    int* data;
    unsigned* hist;
    CUDA_CHECK(cudaMalloc(&data, size_t(n) * 4));
    CUDA_CHECK(cudaMalloc(&hist, BINS * 4));
    CUDA_CHECK(cudaMemcpy(data, h.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
    // One wave of each: as many blocks (or clusters) as fit on the GPU at once.
    CUDA_CHECK(cudaFuncSetAttribute(hist_private, cudaFuncAttributeMaxDynamicSharedMemorySize, BINS * 4));
    int per_sm = 0, clusters = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hist_private, 1024, BINS * 4));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CLUSTER * dev.sms);
    cfg.blockDim = dim3(512);
    CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, hist_cluster, &cfg));
    const int priv_blocks = per_sm * dev.sms, cl_blocks = clusters * CLUSTER;
    std::printf("  private: %d block(s) of 1,024 threads per SM; clusters: %d of 4 blocks of 512 threads (%.2f blocks per SM)\n",
                per_sm, clusters, double(cl_blocks) / dev.sms);
    auto cluster = [&] { CUDA_CHECK(cudaMemsetAsync(hist, 0, BINS * 4)); hist_cluster<<<cl_blocks, 512>>>(data, n, hist); };
    auto priv = [&] { CUDA_CHECK(cudaMemsetAsync(hist, 0, BINS * 4)); hist_private<<<priv_blocks, 1024, BINS * 4>>>(data, n, hist); };
    priv(); CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(got.data(), hist, BINS * 4, cudaMemcpyDeviceToHost));
    r.check("private histogram is correct", got == want);
    cluster(); CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(got.data(), hist, BINS * 4, cudaMemcpyDeviceToHost));
    const bool okc = got == want;
    r.check("cluster histogram is correct", okc);
    const float t_priv = gw::time_kernel(priv), t_cl = gw::time_kernel(cluster);
    r.metric("hist_private_gelems", n / (t_priv * 1e-3) / 1e9, "G elements/s");
    if (okc) {
      r.metric("hist_cluster_gelems", n / (t_cl * 1e-3) / 1e9, "G elements/s");
      r.metric("cluster_vs_private", t_priv / t_cl, "x");
    }
    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaFree(hist));
  }

  // ---- C ----
  {
    const int N = 8192;
    std::printf("\nC. cuBLAS FP16 GEMM, %d^3, FP32 accumulation\n", N);
    __half *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, size_t(N) * N * 2));
    CUDA_CHECK(cudaMalloc(&B, size_t(N) * N * 2));
    CUDA_CHECK(cudaMalloc(&C, size_t(N) * N * 2));
    {  // small varied values: an all-zero matrix draws less power and flatters the clock
      std::vector<__half> hv(size_t(N) * N);
      for (size_t i = 0; i < hv.size(); i++) hv[i] = __float2half(float(int(uint32_t(i) * 2654435761u >> 26) - 32) / 64.f);
      CUDA_CHECK(cudaMemcpy(A, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(B, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    }
    cublasHandle_t hd;
    CUBLAS_CHECK(cublasCreate(&hd));
    const float one = 1.f, zero = 0.f;
    auto gemm = [&] {
      CUBLAS_CHECK(cublasGemmEx(hd, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, CUDA_R_16F, N, A, CUDA_R_16F, N, &zero, C,
                                CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    gemm(); CUDA_CHECK_LAUNCH();
    float ms = gw::time_kernel(gemm, 10, 3);
    const double tf = 2.0 * N * N * N / (ms * 1e-3) / 1e12;
    r.metric("cublas_fp16_tflops", tf, "TFLOP/s");
    if (const char* env = std::getenv("GW_PEAK_TFLOPS")) r.metric("cublas_fp16_pct_peak", 100 * tf / std::atof(env), "% of GW_PEAK_TFLOPS");
    std::printf("  now profile it: make ncu-gemm (see the lab page for what to read)\n");
    CUBLAS_CHECK(cublasDestroy(hd));
    CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(B)); CUDA_CHECK(cudaFree(C));
  }

  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
