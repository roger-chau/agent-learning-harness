// Lab 15: Correctness and measurement.
//
//   A. Four kernels, each with a bug of a kind Chapter 15.1 catalogues. Their outputs may look right on some
//      runs and some GPUs. Find each bug with compute-sanitizer (make sanitize runs memcheck, racecheck,
//      initcheck and synccheck on them), fix it, and get every tool to report nothing.
//   B. The statistics of Chapter 15.3: Mann–Whitney U and the Hodges–Lehmann shift with a confidence
//      interval, checked on fixed cases, then used on real timings: an interleaved A/B comparison, an
//      interleaved A/A control, and an A/A comparison run the naive way, all of one and then all of the other.
#include "gw.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------------------
// A. Four kernels to repair. Change how they compute, not what.
// ---------------------------------------------------------------------------------------
constexpr int TILE = 32;

// Transposes an n x n matrix through a shared-memory tile, with blocks of 32 x 8 threads. PAD = 1 pads each
// tile row by one float (Lab 2); PAD = 0 doesn't.
template <int PAD>
__global__ void transpose(const float* __restrict__ in, float* __restrict__ out, int n) {
  __shared__ float tile[TILE][TILE + PAD];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += 8)
    if (x < n && y + j < n) tile[threadIdx.y + j][threadIdx.x] = in[size_t(y + j) * n + x];
  x = blockIdx.y * TILE + threadIdx.x, y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += 8)
    if (x < n && y + j < n) out[size_t(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
}

// y = a·x + y over n floats, four per thread with 16-byte accesses.
__global__ void saxpy4(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
  const int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const float4 xv = *reinterpret_cast<const float4*>(x + i);
    float4 yv = *reinterpret_cast<const float4*>(y + i);
    yv.x += a * xv.x, yv.y += a * xv.y, yv.z += a * xv.z, yv.w += a * xv.w;
    *reinterpret_cast<float4*>(y + i) = yv;
  }
}

// sums[r] = the sum of row r of a matrix with n columns. Block (c, r) adds columns 256c … 256c + 255 of row r.
__global__ void row_sums(const float* __restrict__ a, float* __restrict__ sums, int n) {
  __shared__ float s[256];
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  s[threadIdx.x] = c < n ? a[size_t(r) * n + c] : 0.f;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(&sums[r], s[0]);
}

// out[b] = the largest positive value among block b's 256 elements of v, or 0 if there is none.
__global__ void block_max(const float* __restrict__ v, float* __restrict__ out, int n) {
  __shared__ float s[256];
  const int i = blockIdx.x * 256 + threadIdx.x;
  const float x = i < n ? v[i] : 0.f;
  if (x > 0) {
    s[threadIdx.x] = x;
    __syncthreads();
  } else {
    s[threadIdx.x] = 0.f;
    __syncthreads();
  }
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}

// Given: wait for the GPU, but not forever: a barrier bug can hang a kernel.
static void finish(const char* what) {
  const auto t0 = std::chrono::steady_clock::now();
  cudaError_t e;
  while ((e = cudaStreamQuery(0)) == cudaErrorNotReady) {
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
      std::fprintf(stderr, "%s has not finished after 120 s: a hang is one symptom of a barrier bug\n", what);
      std::exit(3);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CUDA_CHECK(e);
}

// Given: cudaMalloc returns memory holding whatever was there before. This makes it likely to be non-zero,
// as it is in a long-running server.
static void dirty_the_allocator(size_t bytes) {
  void* p;
  CUDA_CHECK(cudaMalloc(&p, bytes));
  CUDA_CHECK(cudaMemset(p, 0x5a, bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(p));
}

// The four kernels on small inputs. Returns how many produced the right output.
static int run_bugs(gw::Report* r) {
  int good = 0;
  auto report = [&](const char* what, bool ok) {
    if (r) r->check(what, ok);
    good += ok;
  };
  {
    const int n = 300;  // not a multiple of the tile
    std::vector<float> h(n * n), got(n * n);
    for (int i = 0; i < n * n; i++) h[i] = float(i % 1013) - 506.f;
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, n * n * 4));
    CUDA_CHECK(cudaMalloc(&out, n * n * 4));
    CUDA_CHECK(cudaMemcpy(in, h.data(), n * n * 4, cudaMemcpyHostToDevice));
    transpose<1><<<dim3((n + TILE - 1) / TILE, (n + TILE - 1) / TILE), dim3(TILE, 8)>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
    finish("transpose");
    CUDA_CHECK(cudaMemcpy(got.data(), out, n * n * 4, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < n && ok; i++)
      for (int j = 0; j < n && ok; j++) ok = got[size_t(i) * n + j] == h[size_t(j) * n + i];
    report("transpose output is correct", ok);
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
  }
  {
    const int n = 4099;
    std::vector<float> hx(n), hy(n), got(n);
    for (int i = 0; i < n; i++) hx[i] = float(i % 17) - 8.f, hy[i] = float(i % 5);
    float *x, *y;
    CUDA_CHECK(cudaMalloc(&x, n * 4));
    CUDA_CHECK(cudaMalloc(&y, n * 4));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y, hy.data(), n * 4, cudaMemcpyHostToDevice));
    const int threads = (n + 3) / 4;
    saxpy4<<<(threads + 255) / 256, 256>>>(n, 2.f, x, y);
    CUDA_CHECK(cudaGetLastError());
    finish("saxpy4");
    CUDA_CHECK(cudaMemcpy(got.data(), y, n * 4, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < n; i++) ok &= got[i] == hy[i] + 2.f * hx[i];
    report("saxpy4 output is correct", ok);
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
  }
  {
    const int m = 64, n = 1000;
    std::vector<float> h(m * n), got(m);
    for (int i = 0; i < m * n; i++) h[i] = float((i * 7919) % 201 - 100) / 64.f;
    float *a, *sums;
    CUDA_CHECK(cudaMalloc(&a, m * n * 4));
    CUDA_CHECK(cudaMemcpy(a, h.data(), m * n * 4, cudaMemcpyHostToDevice));
    dirty_the_allocator(m * 4);
    CUDA_CHECK(cudaMalloc(&sums, m * 4));
    row_sums<<<dim3((n + 255) / 256, m), 256>>>(a, sums, n);
    CUDA_CHECK(cudaGetLastError());
    finish("row_sums");
    CUDA_CHECK(cudaMemcpy(got.data(), sums, m * 4, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int r = 0; r < m; r++) {
      double want = 0;
      for (int c = 0; c < n; c++) want += h[size_t(r) * n + c];
      ok &= std::fabs(got[r] - want) <= 1e-3;  // the values are multiples of 1/64: the sums are exact
    }
    report("row_sums output is correct", ok);
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(sums));
  }
  {
    const int n = 10000, blocks = (n + 255) / 256;
    std::vector<float> h(n), got(blocks);
    for (int i = 0; i < n; i++) h[i] = (i / 256 == 3) ? -1.f - float(i % 7) : std::sin(0.37f * float(i)) * 10.f;
    float *v, *out;
    CUDA_CHECK(cudaMalloc(&v, n * 4));
    CUDA_CHECK(cudaMalloc(&out, blocks * 4));
    CUDA_CHECK(cudaMemcpy(v, h.data(), n * 4, cudaMemcpyHostToDevice));
    block_max<<<blocks, 256>>>(v, out, n);
    CUDA_CHECK(cudaGetLastError());
    finish("block_max");
    CUDA_CHECK(cudaMemcpy(got.data(), out, blocks * 4, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int b = 0; b < blocks; b++) {
      float want = 0;
      for (int i = b * 256; i < std::min(n, b * 256 + 256); i++) want = std::max(want, h[i]);
      ok &= got[b] == want;
    }
    report("block_max output is correct", ok);
    CUDA_CHECK(cudaFree(v));
    CUDA_CHECK(cudaFree(out));
  }
  return good;
}

// Given: a hash of this program's own executable, so that `make sanitize` can record which build it checked.
static uint64_t self_hash() {
  std::ifstream f("/proc/self/exe", std::ios::binary);
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  static char buf[1 << 16];
  while (f.read(buf, sizeof buf) || f.gcount())
    for (std::streamsize i = 0; i < f.gcount(); i++) h = (h ^ uint8_t(buf[i])) * 1099511628211ull;
  return h;
}

// ---------------------------------------------------------------------------------------
// B. Statistics. a holds the baseline's times and b the candidate's.
// ---------------------------------------------------------------------------------------
struct MannWhitney {
  double U, z, p;
};
struct Shift {
  double est, lo, hi;
};

// Yours: the judged problem bench-compare's U, z and p. Rank all n = n1 + n2 values together from 1, tied
// values sharing the average of their ranks; U = R1 − n1(n1 + 1)/2, with R1 the sum of a's ranks; μ = n1·n2/2
// and σ² = (n1·n2/12)·((n + 1) − Σ(t³ − t)/(n(n − 1))) over the groups of t tied values; z = (U − μ −
// ½·sign(U − μ))/σ, or 0 if U = μ or σ = 0; p = min(1, erfc(|z|/√2)). A positive z: the candidate is faster.
// Sort, don't count pairs: O(n log n).
MannWhitney mann_whitney(const std::vector<double>& a, const std::vector<double>& b) {
  // TODO(D)
  return {0, 0, 1};
}

// Yours: the Hodges–Lehmann shift, the median of all n1·n2 differences a_i − b_j (the mean of the middle two
// if their count is even), and its 95% confidence interval (Moses): with k = floor(n1·n2/2 −
// 1.96·sqrt(n1·n2·(n1 + n2 + 1)/12)), raised to 1 if it is smaller, the interval runs from the k-th smallest
// difference to the k-th largest.
Shift hodges_lehmann(const std::vector<double>& a, const std::vector<double>& b) {
  // TODO(E)
  return {0, 0, 0};
}

struct StatCase {
  std::vector<double> a, b;
  double want[6];  // U, z, p, shift, lo, hi
};
static StatCase make_case(std::vector<int> a, std::vector<int> b, std::vector<double> want) {
  StatCase c;
  for (int v : a) c.a.push_back(v / 100.0);
  for (int v : b) c.b.push_back(v / 100.0);
  std::copy(want.begin(), want.end(), c.want);
  return c;
}

// Generated by an independent implementation; U also checked by counting pairs. Values in hundredths.
static std::vector<StatCase> stat_cases() {
  std::vector<StatCase> cs;
  cs.push_back(make_case({1000, 1100, 1200, 1300},
                          {900, 1000, 1050},
                          {10.5, 1.4270121360253516, 0.15357639654998384, 1.75, -0.5, 4}));
  cs.push_back(make_case({500, 500, 500},
                          {500, 500},
                          {3, 0, 1, 0, 0, 0}));
  cs.push_back(make_case({750},
                          {700, 800, 750, 690, 910},
                          {2.5, 0, 1, 0, -1.5999999999999996, 0.59999999999999964}));
  cs.push_back(make_case({12030, 11990, 11990, 11880, 12040, 12000, 12220, 11790, 12520, 11350, 12010, 12180, 11960, 11840, 11990, 12140, 12260, 11680, 12040, 11860, 12210, 11890, 12030, 12220, 11930, 12040, 11830, 11930, 11580, 11800},
                          {11640, 11600, 12190, 11270, 11280, 11790, 11870, 11770, 11980, 12180, 11640, 11460, 11710, 11990, 11830, 11700, 11810, 11800, 11380, 11830, 11570, 11690, 11630, 11760, 11940},
                          {603, 3.8471870930090302, 0.0001194817283277271, 2.3500000000000014, 1.2999999999999972, 3.5999999999999943}));
  cs.push_back(make_case({8455, 58134, 8630, 8560, 8385, 8610, 8425, 8445, 8520, 8725, 8355, 8425, 8510, 8355, 8505, 8685, 8210, 8495, 8375, 60930, 8580, 8585, 8470, 8330, 8500, 8545, 8495, 8770, 8610, 8350, 8430, 8535, 8300, 8460, 8390, 8515, 8510, 8390, 8690, 8400},
                          {8635, 8640, 8240, 8560, 8525, 8475, 8420, 8400, 8655, 8610, 64817, 8675, 8530, 8735, 8420, 8490, 8660, 8355, 8395, 8510, 8585, 8680, 8805, 8530, 8470, 8640, 8370, 8380, 8815, 8585, 8590, 8405, 8745, 8375, 8490, 8665, 8455, 64821, 8525, 8560},
                          {624, -1.6890663165115691, 0.091206721963032436, -0.54999999999999716, -1.25, 0.099999999999994316}));
  cs.push_back(make_case({4070, 4020, 4080, 4070, 4160, 4190, 4090, 3960, 3960, 4090, 4020, 4140, 4020, 4160, 4070, 4040, 4050, 4110, 4100, 4050, 4190, 4080, 4130, 3910, 4140, 4060, 4080, 4140, 4120, 4100, 4080, 4150, 4060, 4170, 4210, 4060, 4170, 4140, 4060, 4110, 4200, 4150, 4190, 4120, 4130, 4230, 4100, 4060, 4110, 4140, 4120, 4010, 4140, 4020, 3960, 4040, 4120, 4090, 4090, 4100, 4100, 4070, 4040, 4040, 4210, 4060, 4070, 4040, 4120, 4080, 4030, 4160, 4160, 4050, 4220, 4050, 4180, 4080, 4100, 4120, 4070, 4040, 4080, 4150, 4140, 4040, 4210, 4130, 4070, 4140, 4080, 4060, 4130, 4080, 4060, 4120, 4140, 4080, 4160, 3950, 4090, 4030, 4110, 4130, 4130, 4140, 4260, 4110, 4150, 4030, 4150, 4050, 4030, 4090, 3950, 4060, 4110, 4120, 4050, 4070, 4140, 4050, 4190, 3950, 4100, 4090, 4020, 4120, 4070, 4050, 4090, 4120, 4170, 4220, 4090, 4160, 4000, 4040, 4110, 4160, 4040, 4130, 4240, 4150, 4030, 3990, 3980, 4090, 4130, 4060, 4070, 4120, 4110, 4130, 4060, 4080, 4180, 4140, 4070, 4030, 4140, 4030, 4030, 4160, 4070, 4100, 4020, 4110, 4190, 4080, 4070, 4110, 4120, 4170, 4150, 4100, 4030, 4070, 4110, 3970, 4070, 4240, 4100, 4170, 4120, 4100, 4170, 4040, 4100, 4110, 4100, 3960, 4150, 4110, 4130, 4140, 4170, 4210, 4100, 4120, 4190, 4160, 4080, 4050, 4190, 4200, 4130, 4040, 4080, 4170, 4070, 4150, 4090, 4110, 4020, 4210, 3990, 4090, 4100, 4100, 4130, 4150, 4090, 4170, 4130, 4140, 4100, 4110, 4080, 4040, 4100, 4120, 4140, 4140, 4130, 4080, 4060, 4140, 4070, 4170, 4080, 4100, 4110, 3970, 4090, 4100, 4080, 4130, 4000, 4040, 4130, 4030, 4050, 4060, 4000, 4180, 4130, 4160, 4120, 4060, 4170, 4110, 4040, 4000, 4210, 4160, 4090, 4120, 3960, 4080, 4120, 4060, 4020, 4080, 4080, 4110, 4160, 4070, 4160, 4120, 4210, 4070, 4130, 4040, 4080, 3990, 4050, 4110, 4100, 4120, 4110, 4250, 4040, 4130, 4160, 4150, 4020, 4130, 4110, 4130},
                          {4110, 4130, 3970, 4120, 4130, 4040, 4070, 3970, 4120, 3950, 4080, 4100, 4040, 4030, 4200, 4060, 4050, 4120, 4150, 4090, 4100, 3980, 4190, 4100, 4150, 4110, 4080, 4130, 4220, 4020, 4170, 4030, 3990, 4100, 4180, 4100, 4080, 4100, 4120, 4150, 4000, 4170, 4120, 4100, 3970, 4070, 4130, 4050, 4170, 4070, 4240, 4020, 4010, 4200, 4120, 4100, 4160, 4070, 4060, 3990, 4010, 4100, 4130, 4080, 4120, 4100, 4170, 4140, 4090, 4000, 4030, 4090, 4070, 4160, 4060, 4160, 4180, 4040, 4070, 4030, 4050, 4070, 4110, 4100, 4110, 4050, 4080, 4200, 4030, 4100, 4020, 4000, 4050, 4140, 4200, 3990, 4090, 4080, 4070, 4120, 4110, 4010, 4070, 4160, 4090, 4080, 4020, 4160, 4080, 4100, 4150, 4070, 4160, 4070, 4170, 4080, 4050, 4020, 4090, 4230, 4090, 4120, 4030, 3950, 4130, 3990, 4120, 4010, 4090, 4060, 4130, 4060, 4140, 4050, 4120, 4170, 4040, 4030, 4050, 4100, 4100, 4010, 4170, 4090, 4070, 4120, 3940, 4060, 4020, 3960, 4100, 4150, 3970, 4050, 4100, 4100, 4070, 4150, 4170, 4100, 4140, 4080, 4110, 4020, 4090, 4010, 4100, 4030, 4010, 4120, 4150, 4080, 4080, 4130, 4130, 4090, 4170, 4050, 4030, 4180, 4060, 3950, 4060, 4120, 4030, 4150, 4140, 4030, 4150, 4090, 4100, 4160, 4070, 4140, 3970, 4150, 4060, 4060, 4090, 4040, 4150, 4190, 4060, 4150, 4050, 4090, 4110, 4090, 4110, 4130, 4080, 4070, 4090, 4090, 4110, 4080, 4050, 4110, 3970, 4140, 4020, 4080, 4190, 4130, 4160, 4190, 4010, 4070, 4110, 4100, 4130, 4060, 4130, 4060, 3970, 3990, 4080, 4000, 4090, 4080, 4150, 4180, 4150, 4050, 4100, 4060, 4110, 4120, 4010, 4030, 4200, 4140, 4040, 4160, 4100, 4130, 4070, 4060, 4000, 4010, 4090, 4000, 4020, 4030, 4110, 4130, 4110, 4110, 4090, 4050, 4100, 4170, 3950, 4050, 4050, 4090, 4020, 4120, 4010, 4100},
                          {47038, 2.5013407775088323, 0.012372406251394056, 0.10000000000000142, 0, 0.20000000000000284}));
  return cs;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size();
  return m % 2 ? v[m / 2] : (v[m / 2 - 1] + v[m / 2]) / 2;
}

int main(int argc, char** argv) {
  if (argc > 1 && !std::strcmp(argv[1], "--hash")) {
    std::printf("%016llx\n", (unsigned long long)self_hash());
    return 0;
  }
  if (argc > 1 && !std::strcmp(argv[1], "--bugs")) {  // what make sanitize runs under each tool
    run_bugs(nullptr);
    return 0;
  }
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L15");

  std::printf("\nA. The four kernels\n");
  r.metric("bug_outputs_correct", run_bugs(&r), "of 4 kernels");
  bool clean = false;
  {
    std::ifstream f("sanitize.ok");
    unsigned long long h = 0;
    if (f >> std::hex >> h) clean = h == self_hash();
  }
  r.check("compute-sanitizer found nothing in this build (make sanitize)", clean);

  std::printf("\nB. Statistics\n");
  {
    int bad = 0;
    for (const StatCase& c : stat_cases()) {
      const MannWhitney m = mann_whitney(c.a, c.b);
      const Shift s = hodges_lehmann(c.a, c.b);
      const double got[6] = {m.U, m.z, m.p, s.est, s.lo, s.hi};
      for (int i = 0; i < 6; i++) bad += !(std::fabs(got[i] - c.want[i]) <= 1e-9 * std::fabs(c.want[i]) + 1e-12);
    }
    r.metric("stats_mismatches", bad, "of 36 values in 6 fixed cases");
    r.check("U, z, p and the shift with its interval match the fixed cases", bad == 0);
  }
  {
    const int n = 4096, N = 40;  // 40 timed launches per sample
    float *in, *out;
    CUDA_CHECK(cudaMalloc(&in, size_t(n) * n * 4));
    CUDA_CHECK(cudaMalloc(&out, size_t(n) * n * 4));
    CUDA_CHECK(cudaMemset(in, 0, size_t(n) * n * 4));
    const dim3 grid(n / TILE, n / TILE), block(TILE, 8);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto once = [&](int pad) {  // one launch, in microseconds
      CUDA_CHECK(cudaEventRecord(e0));
      if (pad) transpose<1><<<grid, block>>>(in, out, n);
      else transpose<0><<<grid, block>>>(in, out, n);
      CUDA_CHECK(cudaEventRecord(e1));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      return double(ms) * 1e3;
    };
    auto compare = [&](const char* name, const char* what, const std::vector<double>& a, const std::vector<double>& b, bool ci) {
      const MannWhitney m = mann_whitney(a, b);
      const Shift s = hodges_lehmann(a, b);
      const double base = median(a);
      std::printf("  %s: medians %.2f and %.2f us, shift %+.2f%% [%+.2f%%, %+.2f%%], z = %.2f, p = %.3g\n", what, base, median(b),
                  100 * s.est / base, 100 * s.lo / base, 100 * s.hi / base, m.z, m.p);
      const std::string k(name);
      r.metric(k + "_p", m.p, "two-sided p-value");
      r.metric(k + "_shift_pct", 100 * s.est / base, "% of the baseline's median; positive = candidate faster");
      if (ci) {
        r.metric(k + "_ci_lo_pct", 100 * s.lo / base, "%");
        r.metric(k + "_ci_hi_pct", 100 * s.hi / base, "%");
      }
    };
    for (int i = 0; i < 5; i++) once(1);  // compile and load both kernels before anything is measured
    for (int i = 0; i < 5; i++) once(0);
    std::vector<double> a, b;
    // 1. The naive way: let the GPU rest, then all of one sample and all of the other. Same kernel both times.
    std::this_thread::sleep_for(std::chrono::seconds(3));
    for (int i = 0; i < N; i++) a.push_back(once(1));
    for (int i = 0; i < N; i++) b.push_back(once(1));
    compare("seq_aa", "A/A, all of one then all of the other", a, b, false);
    // 2. The same comparison, interleaved, with the order alternating.
    a.clear(), b.clear();
    for (int i = 0; i < N; i++) {
      if (i % 2) a.push_back(once(1)), b.push_back(once(1));
      else b.push_back(once(1)), a.push_back(once(1));
    }
    compare("aa", "A/A, interleaved", a, b, false);
    // 3. Baseline: unpadded tile; candidate: padded.
    a.clear(), b.clear();
    for (int i = 0; i < N; i++) {
      if (i % 2) a.push_back(once(0)), b.push_back(once(1));
      else b.push_back(once(1)), a.push_back(once(0));
    }
    compare("ab", "A/B (unpadded, padded), interleaved", a, b, true);
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
  }

  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
