// Lab 14: Inference kernels at the bandwidth floor.
//
//   A. A group-quantised INT4 GEMV (W4A16), the core of weight-only quantised decoding: an FP16 GEMV and a
//      naive INT4 GEMV are given; yours must stream the 4-bit weights at the bandwidth floor (Chapter 14.2).
//   B. Mixture-of-experts dispatch and combine: the stable, capacity-limited placement of every (token,
//      choice) pair among its expert's rows, in the order a GShard router places them, and the weighted
//      combine that brings the experts' outputs back to token order (Chapter 14.3).
#include "gw.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

// ---------------------------------------------------------------------------------------
// A. INT4 GEMV. Row r of W has K weights in K/2 bytes: weight 2k in the low nibble of byte k, weight 2k + 1
// in the high nibble. Each group of G consecutive weights of a row has an FP16 scale s and a zero point z
// (0 … 15, one byte each here), and a code q (0 … 15) stands for w = (q − z)·s. y = W x, with x in FP16
// and y in FP32.
// ---------------------------------------------------------------------------------------
constexpr int G = 128;

struct Int4Matrix {
  const uint8_t* q;     // [N][K/2]
  const __half* scale;  // [N][K/G]
  const uint8_t* zero;  // [N][K/G]
  int N, K;
};

// Given: the FP16 reference. One warp per row, 16-byte loads, FP32 accumulation.
__global__ void gemv_fp16(const __half* __restrict__ W, const __half* __restrict__ x, float* __restrict__ y, int N, int K) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= N) return;
  const uint4* w4 = reinterpret_cast<const uint4*>(W + size_t(row) * K);
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  float acc = 0;
#pragma unroll 4
  for (int i = lane; i < K / 8; i += 32) {
    uint4 wv = w4[i], xv = __ldg(&x4[i]);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 a = __half22float2(wh[j]), b = __half22float2(xh[j]);
      acc += a.x * b.x + a.y * b.y;
    }
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[row] = acc;
}

// Given: the naive INT4 GEMV. One warp per row; each lane takes one 4-byte word (8 weights) at a time and
// converts every code with an integer-to-float instruction before subtracting the zero and scaling.
__global__ void int4_gemv_naive(Int4Matrix m, const __half* __restrict__ x, float* __restrict__ y) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= m.N) return;
  const uint32_t* q = reinterpret_cast<const uint32_t*>(m.q + size_t(row) * (m.K / 2));
  const __half* sc = m.scale + size_t(row) * (m.K / G);
  const uint8_t* zp = m.zero + size_t(row) * (m.K / G);
  float acc = 0;
  for (int i = lane; i < m.K / 8; i += 32) {  // word i holds weights 8i … 8i + 7
    const uint32_t w = q[i];
    const int g = 8 * i / G;
    const float s = __half2float(sc[g]), z = float(zp[g]);
#pragma unroll
    for (int j = 0; j < 8; j++) acc += (float((w >> (4 * j)) & 0xFu) - z) * s * __half2float(x[8 * i + j]);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[row] = acc;
}

// Yours: y = W x at the bandwidth floor. Write the kernel(s) and their launch on `stream`; the stub does
// nothing. Chapter 14.2's tools: 16-byte loads of codes, with several in flight per thread; x staged once
// per block in shared memory (or read through the cache); conversion by exponent bias (codes OR-ed into
// 0x6400 with one LOP3 per pair, the bias removed with HSUB2 or HFMA2) instead of integer-to-float
// conversions; paired FP16 arithmetic; and group-sum factoring. Accumulate in FP16 for at most one group,
// then in FP32.
void int4_gemv(const Int4Matrix& m, const __half* x, float* y, cudaStream_t stream) {
  // TODO(A)
}

// ---------------------------------------------------------------------------------------
// B. MoE. T tokens each choose TOPK distinct experts of E: ids[t·TOPK + j] is token t's j-th choice and
// wts[t·TOPK + j] its gate weight. Placement follows GShard: key a = j·T + t orders every token's first
// choice before any token's second, and so on; expert e keeps its first `capacity` keys in key order and
// drops the rest. Kept rows are packed expert after expert: dest = expert_base[e] + position.
// ---------------------------------------------------------------------------------------
constexpr int T = 8192, TOPK = 8, E = 128, D = 2048;  // D: hidden size, in halves (a 4 KB row)
constexpr int CH = 256;                               // keys per chunk, and threads per dispatch block
constexpr int NCHUNKS = T * TOPK / CH;

// Given: per-chunk expert counts. Chunk c holds keys c·CH … c·CH + CH − 1.
__global__ void chunk_counts(const int* __restrict__ ids, int* __restrict__ chunk_hist) {
  __shared__ int h[E];
  for (int e = threadIdx.x; e < E; e += blockDim.x) h[e] = 0;
  __syncthreads();
  const int a = blockIdx.x * CH + threadIdx.x, t = a % T, j = a / T;
  atomicAdd(&h[ids[t * TOPK + j]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) chunk_hist[blockIdx.x * E + e] = h[e];
}

// Given: chunk_start[c][e] = expert e's keys in the chunks before c; expert_base[e] = the rows kept by the
// experts before e; *kept = the rows kept in all. One thread per expert.
__global__ void chunk_scan(const int* __restrict__ chunk_hist, int capacity, int* __restrict__ chunk_start,
                           int* __restrict__ expert_base, int* __restrict__ kept) {
  __shared__ int rows[E];
  const int e = threadIdx.x;
  int run = 0;
  for (int c = 0; c < NCHUNKS; c++) {
    chunk_start[c * E + e] = run;
    run += chunk_hist[c * E + e];
  }
  rows[e] = run < capacity ? run : capacity;
  __syncthreads();
  if (e == 0) {
    int base = 0;
    for (int i = 0; i < E; i++) {
      expert_base[i] = base;
      base += rows[i];
    }
    *kept = base;
  }
}

// Yours: dest[t·TOPK + j] for every key of this block's chunk, one thread per key: expert_base[e] plus
// the key's position among expert e's keys, or −1 if the position is capacity or more. The position is
// chunk_start[c][e] plus the number of earlier keys in this chunk with the same expert: within a warp,
// __match_any_sync finds the lanes with the same expert; across warps, count each warp's keys per expert
// in shared memory and add the counts of the earlier warps. No sorting, and the result is deterministic.
__global__ void dispatch(const int* __restrict__ ids, const int* __restrict__ chunk_start, const int* __restrict__ expert_base,
                         int capacity, int* __restrict__ dest) {
  // TODO(B)
}

// Given: the gather. One warp per (token, choice): copy the token's row to its destination row, scaled by
// a stand-in for expert e's computation (1 + e/E), so that the combine has something to undo.
__global__ void gather(const __half* __restrict__ x, const int* __restrict__ ids, const int* __restrict__ dest,
                       __half* __restrict__ rows) {
  const int pair = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (pair >= T * TOPK) return;
  const int d = dest[pair];
  if (d < 0) return;
  const float s = 1.f + float(ids[pair]) / E;
  const uint4* src = reinterpret_cast<const uint4*>(x + size_t(pair / TOPK) * D);
  uint4* dst = reinterpret_cast<uint4*>(rows + size_t(d) * D);
  for (int i = lane; i < D / 8; i += 32) {
    uint4 v = src[i];
    __half2* h = reinterpret_cast<__half2*>(&v);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __half22float2(h[k]);
      h[k] = __floats2half2_rn(f.x * s, f.y * s);
    }
    dst[i] = v;
  }
}

// Yours: y[t] = Σ_j wts[t·TOPK + j] · rows[dest[t·TOPK + j]] over the token's kept choices (dest ≥ 0),
// accumulated in FP32 and rounded to FP16 once. Write the kernel and its launch; the stub does nothing.
void combine(const __half* rows, const int* dest, const float* wts, __half* y, cudaStream_t stream) {
  // TODO(C)
}

// ---------------------------------------------------------------------------------------

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static inline uint32_t next_u32() {  // xorshift64*: fast enough for hundreds of millions of values
  rng_state ^= rng_state >> 12, rng_state ^= rng_state << 25, rng_state ^= rng_state >> 27;
  return uint32_t((rng_state * 0x2545F4914F6CDD1Dull) >> 32);
}
static inline float next_unit() { return (next_u32() >> 8) * (1.f / 16777216.f); }  // [0, 1)

int main() {
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L14");

  // ---- A ----
  {
    const int N = 28672, K = 8192, NG = K / G;  // the shape of a 70B-class model's MLP up-projection
    std::printf("\nA. y = W x with W %d x %d: INT4 codes %zu MB, FP16 %zu MB\n", N, K, (size_t(N) * K / 2) >> 20,
                (size_t(N) * K * 2) >> 20);
    std::vector<uint8_t> hq(size_t(N) * K / 2), hz(size_t(N) * NG);
    std::vector<__half> hs(size_t(N) * NG), hx(K), hw16(size_t(N) * K);
    for (auto& b : hq) b = uint8_t(next_u32());
    for (auto& z : hz) z = uint8_t(next_u32() % 16);
    for (auto& s : hs) s = __float2half(0.005f + 0.015f * next_unit());
    for (auto& v : hx) v = __float2half(2.f * next_unit() - 1.f);
    std::vector<double> want(N), bound(N), xd(K);
    for (int c = 0; c < K; c++) xd[c] = __half2float(hx[c]);
    for (int row = 0; row < N; row++) {
      double acc = 0, mag = 0;
      for (int g = 0; g < NG; g++) {
        const double s = __half2float(hs[size_t(row) * NG + g]);
        const int z = hz[size_t(row) * NG + g];
        __half lut[16];  // the FP16 matrix holds the same weights, rounded
        for (int code = 0; code < 16; code++) lut[code] = __float2half(float((code - z) * s));
        for (int c = g * G; c < (g + 1) * G; c++) {
          const int code = (hq[(size_t(row) * K + c) / 2] >> (4 * (c & 1))) & 0xF;
          const double p = (code - z) * s * xd[c];
          hw16[size_t(row) * K + c] = lut[code];
          acc += p, mag += std::fabs(p);
        }
      }
      want[row] = acc, bound[row] = mag;
    }
    // Three copies of the INT4 matrix, used in turn, so that no run finds the previous run's weights in L2.
    uint8_t *dq, *dz;
    __half *ds, *dx, *dw16;
    float* dy;
    const size_t qb = hq.size(), sb = hs.size() * 2, zb = hz.size();
    CUDA_CHECK(cudaMalloc(&dq, 3 * qb));
    CUDA_CHECK(cudaMalloc(&ds, 3 * sb));
    CUDA_CHECK(cudaMalloc(&dz, 3 * zb));
    for (int c = 0; c < 3; c++) {
      CUDA_CHECK(cudaMemcpy(dq + c * qb, hq.data(), qb, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy((uint8_t*)ds + c * sb, hs.data(), sb, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dz + c * zb, hz.data(), zb, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&dx, K * 2));
    CUDA_CHECK(cudaMalloc(&dw16, hw16.size() * 2));
    CUDA_CHECK(cudaMalloc(&dy, N * 4));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw16, hw16.data(), hw16.size() * 2, cudaMemcpyHostToDevice));
    Int4Matrix mats[3];
    for (int c = 0; c < 3; c++) mats[c] = {dq + c * qb, ds + c * (sb / 2), dz + c * zb, N, K};
    std::vector<float> got(N);
    auto check = [&](const char* what) {
      CUDA_CHECK(cudaMemcpy(got.data(), dy, N * 4, cudaMemcpyDeviceToHost));
      int bad = 0;
      for (int row = 0; row < N; row++) bad += !(std::fabs(got[row] - want[row]) <= 4e-3 * bound[row] + 1e-6);
      r.check(what, bad == 0);
      CUDA_CHECK(cudaMemset(dy, 0, N * 4));
      return bad == 0;
    };
    int rot = 0;
    auto fp16 = [&] { gemv_fp16<<<N / 8, 256>>>(dw16, dx, dy, N, K); };
    auto naive = [&] { int4_gemv_naive<<<N / 8, 256>>>(mats[rot++ % 3], dx, dy); };
    auto mine = [&] { int4_gemv(mats[rot++ % 3], dx, dy, 0); };
    CUDA_CHECK(cudaMemset(dy, 0, N * 4));
    fp16(); CUDA_CHECK_LAUNCH(); check("FP16 GEMV is correct");
    naive(); CUDA_CHECK_LAUNCH(); check("naive INT4 GEMV is correct");
    mine(); CUDA_CHECK_LAUNCH(); const bool ok = check("your INT4 GEMV is correct (|error| <= 4e-3 * sum |w x| per row)");
    const double b16 = double(N) * K * 2 + K * 2 + N * 4, b4 = double(qb) + sb + zb + K * 2 + N * 4;
    const float t16 = gw::time_kernel(fp16), tn = gw::time_kernel(naive);
    r.metric("fp16_pct_peak", 100 * gw::gbs(b16, t16) / dev.peak_gbs, "% of peak bandwidth");
    r.metric("naive_pct_peak", 100 * gw::gbs(b4, tn) / dev.peak_gbs, "% of peak bandwidth");
    if (ok) {
      const float t4 = gw::time_kernel(mine);
      r.metric("int4_pct_peak", 100 * gw::gbs(b4, t4) / dev.peak_gbs, "% of peak bandwidth");
      r.metric("int4_us", t4 * 1e3, "us");
      r.metric("int4_vs_fp16", t16 / t4, "x (bytes alone would give 3.9x)");
      r.metric("int4_vs_naive", tn / t4, "x");
    }
    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(ds)); CUDA_CHECK(cudaFree(dz));
    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dw16)); CUDA_CHECK(cudaFree(dy));
  }

  // ---- B ----
  {
    const int capacity = (5 * T * TOPK / E + 3) / 4;  // capacity factor 1.25
    std::printf("\nB. MoE: %d tokens, top-%d of %d experts, capacity %d rows per expert, rows of %d KB\n", T, TOPK, E, capacity, D * 2 / 1024);
    // Skewed routing: expert popularity follows a power law over a random ranking of the experts.
    std::mt19937 rng(14);
    std::vector<int> rank(E);
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    std::vector<double> pop(E);
    for (int e = 0; e < E; e++) pop[e] = std::pow(rank[e] + 1.0, -0.3);
    std::vector<int> ids(T * TOPK);
    std::vector<float> wts(T * TOPK);
    for (int t = 0; t < T; t++) {
      std::vector<double> p = pop;
      double sum = 0;
      for (int j = 0; j < TOPK; j++) {
        std::discrete_distribution<int> pick(p.begin(), p.end());
        const int e = pick(rng);
        ids[t * TOPK + j] = e, p[e] = 0;  // without replacement
        wts[t * TOPK + j] = std::exp(float(TOPK - j) * 0.3f + float(rng() % 1000) * 1e-3f);
        sum += wts[t * TOPK + j];
      }
      for (int j = 0; j < TOPK; j++) wts[t * TOPK + j] = float(wts[t * TOPK + j] / sum);
    }
    // The reference placement.
    std::vector<int> count(E, 0), dest_ref(T * TOPK), base(E);
    std::vector<int> pos(T * TOPK);
    for (int a = 0; a < T * TOPK; a++) {
      const int t = a % T, j = a / T;
      pos[t * TOPK + j] = count[ids[t * TOPK + j]]++;
    }
    int kept = 0, worst = 0;
    for (int e = 0; e < E; e++) base[e] = kept, kept += std::min(count[e], capacity), worst = std::max(worst, count[e]);
    for (int i = 0; i < T * TOPK; i++) dest_ref[i] = pos[i] < capacity ? base[ids[i]] + pos[i] : -1;
    std::printf("  kept %d of %d (token, choice) pairs; the busiest expert was chosen %d times\n", kept, T * TOPK, worst);

    std::vector<__half> hx(size_t(T) * D);
    for (auto& v : hx) v = __float2half(2.f * next_unit() - 1.f);
    int *d_ids, *d_hist, *d_start, *d_base, *d_kept, *d_dest, *d_dest_ref;
    float* d_w;
    __half *d_x, *d_rows, *d_y;
    CUDA_CHECK(cudaMalloc(&d_ids, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_w, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_hist, NCHUNKS * E * 4));
    CUDA_CHECK(cudaMalloc(&d_start, NCHUNKS * E * 4));
    CUDA_CHECK(cudaMalloc(&d_base, E * 4));
    CUDA_CHECK(cudaMalloc(&d_kept, 4));
    CUDA_CHECK(cudaMalloc(&d_dest, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_dest_ref, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_rows, size_t(T) * TOPK * D * 2));
    CUDA_CHECK(cudaMalloc(&d_y, hx.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), T * TOPK * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, wts.data(), T * TOPK * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dest_ref, dest_ref.data(), T * TOPK * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    auto run_dispatch = [&] {
      chunk_counts<<<NCHUNKS, CH>>>(d_ids, d_hist);
      chunk_scan<<<1, E>>>(d_hist, capacity, d_start, d_base, d_kept);
      dispatch<<<NCHUNKS, CH>>>(d_ids, d_start, d_base, capacity, d_dest);
    };
    CUDA_CHECK(cudaMemset(d_dest, 0x7f, T * TOPK * 4));
    run_dispatch(); CUDA_CHECK_LAUNCH();
    std::vector<int> got_dest(T * TOPK);
    CUDA_CHECK(cudaMemcpy(got_dest.data(), d_dest, T * TOPK * 4, cudaMemcpyDeviceToHost));
    const bool ok_dispatch = got_dest == dest_ref;
    r.check("dispatch matches the GShard placement with capacity, exactly", ok_dispatch);
    if (ok_dispatch) r.metric("dispatch_us", gw::time_kernel(run_dispatch) * 1e3, "us for counts, scan and dispatch");

    // The gather and the combine use the reference placement, so each part is judged on its own.
    auto run_gather = [&] { gather<<<T * TOPK / 8, 256>>>(d_x, d_ids, d_dest_ref, d_rows); };
    auto run_combine = [&] { combine(d_rows, d_dest_ref, d_w, d_y, 0); };
    run_gather(); CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemset(d_y, 0, hx.size() * 2));
    run_combine(); CUDA_CHECK_LAUNCH();
    std::vector<__half> got(hx.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, hx.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int t = 0; t < T; t++)
      for (int i = 0; i < D; i++) {
        double acc = 0, mag = 0;
        for (int j = 0; j < TOPK; j++) {
          if (dest_ref[t * TOPK + j] < 0) continue;
          const float s = 1.f + float(ids[t * TOPK + j]) / E;
          const double v = __half2float(__float2half_rn(__half2float(hx[size_t(t) * D + i]) * s));
          acc += wts[t * TOPK + j] * v, mag += std::fabs(wts[t * TOPK + j] * v);
        }
        bad += !(std::fabs(__half2float(got[size_t(t) * D + i]) - acc) <= 1e-3 * mag + 1e-6);
      }
    const bool ok_combine = bad == 0;
    r.check("combine is correct (|error| <= 1e-3 * sum |w v| per element)", ok_combine);
    const double row = D * 2.0;
    const float tg = gw::time_kernel(run_gather);
    r.metric("gather_pct_peak", 100 * gw::gbs(kept * row + T * row, tg) / dev.peak_gbs, "% of peak bandwidth (given gather)");
    if (ok_combine) {
      const float tc = gw::time_kernel(run_combine);
      r.metric("combine_pct_peak", 100 * gw::gbs(kept * row + T * row + T * TOPK * 8.0, tc) / dev.peak_gbs, "% of peak bandwidth");
      r.metric("combine_us", tc * 1e3, "us");
    }
    for (void* p : {(void*)d_ids, (void*)d_w, (void*)d_hist, (void*)d_start, (void*)d_base, (void*)d_kept, (void*)d_dest,
                    (void*)d_dest_ref, (void*)d_x, (void*)d_rows, (void*)d_y})
      CUDA_CHECK(cudaFree(p));
  }

  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
