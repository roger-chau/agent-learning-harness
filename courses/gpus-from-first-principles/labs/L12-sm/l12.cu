// Lab 12: inside the SM, measured.
//
//   A. A latency ladder: one thread chases pointers through working sets from 4 KB to 128 MB, so each
//      load waits for the previous one; the plateaus are L1, L2 and DRAM (Chapter 12.3).
//   B. FFMA latency and ILP: one warp runs 1, 2, 4 and 8 independent dependency chains; the cycles per
//      iteration show the pipeline latency and how much independent work hides it (Chapter 12.1).
//   C. Bank conflicts: one warp reads rows and columns of a 32 x 32 shared-memory tile, without and with
//      padding (Chapters 2.4 and 12.2).
#include "gw.h"

#include <cstdint>
#include <numeric>
#include <random>

// ---------------------------------------------------------------------------------------
// A. Pointer chase.
// ---------------------------------------------------------------------------------------
// Given: one thread follows next[] for `steps` loads, once to warm the caches, once timed.
__global__ void chase(const uint32_t* __restrict__ next, uint32_t start, int steps, uint32_t* out, long long* cycles) {
  uint32_t p = start;
  for (int i = 0; i < steps; i++) p = next[p];
  long long t0 = clock64();
  for (int i = 0; i < steps; i++) p = next[p];
  long long t1 = clock64();
  *out = p;  // keeps the chain live
  *cycles = t1 - t0;
}

// Yours: fill next[] (already sized to lines * 32 entries, one 128-byte line = 32 uint32 slots) so that
// starting from slot 0 the chase visits the first slot of every line exactly once, in a random order,
// and then returns to slot 0: a single random cycle over the lines. Use `rng`. Random order defeats
// the prefetchers; one slot per line makes every load touch a new line.
void build_cycle(std::vector<uint32_t>& next, size_t lines, std::mt19937& rng) {
  // TODO(A)
}

// ---------------------------------------------------------------------------------------
// B. FFMA chains.
// ---------------------------------------------------------------------------------------
template <int ILP>
__global__ void ffma_chains(float x, float y, int iters, float* out, long long* cycles) {
  float a[ILP];
#pragma unroll
  for (int k = 0; k < ILP; k++) a[k] = float(k + threadIdx.x);
  long long t0 = clock64();
  for (int i = 0; i < iters; i++) {
    // TODO(B): update every accumulator once, a[k] = fmaf(a[k], x, y), with the loop over k unrolled so
    // the ILP chains are independent instructions.
  }
  long long t1 = clock64();
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < ILP; k++) s += a[k];
  out[threadIdx.x] = s;
  if (threadIdx.x == 0) *cycles = t1 - t0;
}

// ---------------------------------------------------------------------------------------
// C. Shared-memory banks.
// ---------------------------------------------------------------------------------------
// Yours: where element (row, col) of a 32 x 32 tile lives when each row is padded by one float, so
// that a column read touches 32 different banks (the tile has room for 32 x 33 floats).
__device__ int index_padded(int row, int col) {
  // TODO(C)
  return row * 32 + col;
}

// Given. mode 0: lane l reads row c (tile[c][l]); mode 1: column c (tile[l][c]) unpadded; mode 2: column c
// padded, through index_padded. The tile holds row * 32 + col at element (row, col) in every layout.
__global__ void smem_read(int mode, int reps, float* out, long long* cycles) {
  __shared__ float tile[32 * 33];
  int l = threadIdx.x;
  for (int row = 0; row < 32; row++) {
    int at = mode == 2 ? index_padded(row, l) : row * 32 + l;
    tile[at] = float(row * 32 + l);
  }
  __syncwarp();
  float s = 0.f;
  long long t0 = clock64();
  for (int i = 0; i < reps; i++) {
    int c = (i * 7) & 31;
    int at = mode == 0 ? c * 32 + l : mode == 1 ? l * 32 + c : index_padded(l, c);
    s += tile[at];
  }
  long long t1 = clock64();
  out[l] = s;
  if (l == 0) *cycles = t1 - t0;
}

// ---------------------------------------------------------------------------------------

int main() {
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L12");
  uint32_t* d_out;
  long long* d_cyc;
  CUDA_CHECK(cudaMalloc(&d_out, 1024 * 4));
  CUDA_CHECK(cudaMalloc(&d_cyc, 8));

  // ---- A ----
  {
    std::printf("\nA. Pointer chase: cycles per dependent load\n");
    std::mt19937 rng(12);
    bool cycle_ok = true;
    double l1 = 0, l2 = 0, dram = 0;
    const size_t l2_probe = std::max<size_t>(dev.l2_bytes / 4, 256 << 10);
    for (size_t ws = 4 << 10; ws <= (size_t(128) << 20); ws *= 2) {
      const size_t lines = ws / 128;
      std::vector<uint32_t> next(lines * 32, 0xFFFFFFFFu);
      build_cycle(next, lines, rng);
      // verify: a single cycle through the first slot of every line
      std::vector<char> seen(lines, 0);
      uint32_t p = 0;
      size_t visited = 0;
      for (size_t i = 0; i < lines; i++) {
        if (p >= next.size() || p % 32 || seen[p / 32]) { cycle_ok = false; break; }
        seen[p / 32] = 1;
        visited++;
        p = next[p];
      }
      if (visited != lines || p != 0) cycle_ok = false;
      if (!cycle_ok) break;
      uint32_t* d_next;
      CUDA_CHECK(cudaMalloc(&d_next, next.size() * 4));
      CUDA_CHECK(cudaMemcpy(d_next, next.data(), next.size() * 4, cudaMemcpyHostToDevice));
      const int steps = int(std::min<size_t>(std::max<size_t>(lines, 8192), 1 << 19));
      chase<<<1, 1>>>(d_next, 0, steps, d_out, d_cyc);
      CUDA_CHECK_LAUNCH();
      long long cyc = 0;
      CUDA_CHECK(cudaMemcpy(&cyc, d_cyc, 8, cudaMemcpyDeviceToHost));
      double per = double(cyc) / steps;
      std::printf("  %9zu KB  %7.1f cycles\n", ws >> 10, per);
      if (ws == (8 << 10)) l1 = per;
      if (ws <= l2_probe) l2 = per;
      if (ws == (size_t(128) << 20)) dram = per;
      CUDA_CHECK(cudaFree(d_next));
    }
    r.check("build_cycle makes one random cycle over every line", cycle_ok);
    if (cycle_ok) {
      r.metric("l1_cycles", l1, "cycles (8 KB)");
      r.metric("l2_cycles", l2, "cycles (about a quarter of L2)");
      r.metric("dram_cycles", dram, "cycles (128 MB)");
      r.metric("dram_vs_l1", dram / l1, "x");
    }
  }

  // ---- B ----
  {
    std::printf("\nB. One warp, ILP independent FFMA chains\n");
    const int iters = 4096;
    float* d_f;
    CUDA_CHECK(cudaMalloc(&d_f, 32 * 4));
    double per_iter[4] = {0, 0, 0, 0};
    bool ok = true;
    auto run = [&](auto kernel, int ilp, int slot) {
      kernel<<<1, 32>>>(1.f, 1.f, iters, d_f, d_cyc);    // x = y = 1 at run time: a += 1, exact
      CUDA_CHECK_LAUNCH();
      kernel<<<1, 32>>>(1.f, 1.f, iters, d_f, d_cyc);
      CUDA_CHECK_LAUNCH();
      long long cyc = 0;
      std::vector<float> h(32);
      CUDA_CHECK(cudaMemcpy(&cyc, d_cyc, 8, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h.data(), d_f, 32 * 4, cudaMemcpyDeviceToHost));
      for (int t = 0; t < 32; t++) {
        float want = float(ilp * (ilp - 1) / 2 + ilp * (t + iters));
        ok = ok && h[t] == want;
      }
      per_iter[slot] = double(cyc) / iters;
      std::printf("  ILP %d: %6.2f cycles per iteration, %5.2f per FFMA\n", ilp, per_iter[slot], per_iter[slot] / ilp);
    };
    run(ffma_chains<1>, 1, 0);
    run(ffma_chains<2>, 2, 1);
    run(ffma_chains<4>, 4, 2);
    run(ffma_chains<8>, 8, 3);
    r.check("every chain ran its FFMAs", ok);
    r.metric("ffma_latency_cycles", per_iter[0], "cycles (ILP 1)");
    r.metric("ffma_cycles_per_op_ilp8", per_iter[3] / 8, "cycles");
    r.metric("ilp_gain", per_iter[0] / (per_iter[3] / 8), "x per FFMA, ILP 8 over ILP 1");
    CUDA_CHECK(cudaFree(d_f));
  }

  // ---- C ----
  {
    std::printf("\nC. 32 x 32 shared tile, one warp\n");
    const int reps = 4096;
    float* d_f;
    CUDA_CHECK(cudaMalloc(&d_f, 32 * 4));
    double cyc_of[3];
    bool ok = true;
    for (int mode = 0; mode < 3; mode++) {
      smem_read<<<1, 32>>>(mode, reps, d_f, d_cyc);
      CUDA_CHECK_LAUNCH();
      smem_read<<<1, 32>>>(mode, reps, d_f, d_cyc);
      CUDA_CHECK_LAUNCH();
      long long cyc = 0;
      std::vector<float> h(32);
      CUDA_CHECK(cudaMemcpy(&cyc, d_cyc, 8, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h.data(), d_f, 32 * 4, cudaMemcpyDeviceToHost));
      for (int l = 0; l < 32; l++) {               // the sum of the elements this lane read
        double want = 0;
        for (int i = 0; i < reps; i++) {
          int c = (i * 7) & 31;
          want += mode == 0 ? c * 32 + l : l * 32 + c;
        }
        ok = ok && std::fabs(h[l] - want) <= 1e-6 * want + 1;
      }
      cyc_of[mode] = double(cyc) / reps;
      std::printf("  %-16s %6.2f cycles per read\n", mode == 0 ? "row" : mode == 1 ? "column" : "column, padded", cyc_of[mode]);
    }
    r.check("index_padded reads the right elements", ok);
    r.metric("smem_conflict_slowdown", cyc_of[1] / cyc_of[0], "x (column over row)");
    r.metric("smem_padded_vs_row", cyc_of[2] / cyc_of[0], "x");
    CUDA_CHECK(cudaFree(d_f));
  }

  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_cyc));
  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
