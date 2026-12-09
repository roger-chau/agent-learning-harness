// Lab 11: the host, the bus and the numbers.
//
//   A. Moving data: pageable against pinned copies, and managed memory faulted in page by page against
//      prefetched (Chapter 11.1).
//   B. Launch overhead: 2,048 tiny kernels launched one by one against the same launches replayed from a
//      CUDA graph (Chapter 11.1).
//   C. FP8 from the bits up: float to E4M3 with round-to-nearest-even and saturation, checked bit for bit
//      against CUDA's own conversion on all 2^32 float bit patterns (Chapter 11.5).
#include "gw.h"

#include <cuda_fp8.h>

#include <chrono>
#include <cstdint>

// ---------------------------------------------------------------------------------------
// A. Moving data.
// ---------------------------------------------------------------------------------------
// Given: reads and writes every element once.
__global__ void touch(float* x, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    x[i] = x[i] * 2.f + 1.f;
}

// Yours: move the managed buffer to the GPU before the kernel needs it, asynchronously on stream s
// (one call: see Chapter 11.1).
void prefetch_to_gpu(float* m, size_t bytes, int device, cudaStream_t s) {
  // TODO(A)
}

// ---------------------------------------------------------------------------------------
// B. Launch overhead.
// ---------------------------------------------------------------------------------------
// Given: almost no work, so the time per launch is the launch overhead.
__global__ void tiny(float* x, int i) {
  if (threadIdx.x == 0) x[i & 1023] += 1.f;
}

// Yours: capture `kernels` launches of tiny<<<1, 32, 0, s>>>(x, i), for i = 0 … kernels − 1, into a
// graph on stream s, instantiate it and return the executable graph (nullptr until you write it).
cudaGraphExec_t capture_tiny(float* x, int kernels, cudaStream_t s) {
  cudaGraphExec_t exec = nullptr;
  // TODO(B): cudaStreamBeginCapture, the launches, cudaStreamEndCapture, cudaGraphInstantiate.
  return exec;
}

// ---------------------------------------------------------------------------------------
// C. FP8 E4M3 (OCP): 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits. No infinities; S.1111.111 is
// NaN; the largest finite value is 448 (S.1111.110). Exponent field 0 holds subnormals, m/8 · 2^-6.
// ---------------------------------------------------------------------------------------
__host__ __device__ inline uint32_t bits_of(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

// Given, for printing: E4M3 bits back to a float.
__host__ __device__ inline float decode_e4m3(uint8_t b) {
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
  return s ? -v : v;
}

// Yours: the E4M3 bits for f. Round to nearest, ties to even; anything that would round above 448,
// infinity included, saturates to ±448; NaN gives a NaN (either sign); keep subnormals and signed zeros.
__host__ __device__ inline uint8_t encode_e4m3(float f) {
  // TODO(C)
  return 0;
}

// Given: compares encode_e4m3 with CUDA's conversion for bit patterns [base, base + gridDim·blockDim).
__global__ void check_e4m3(uint64_t base, unsigned long long* mismatches, uint32_t* first_bad) {
  uint64_t idx = base + blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
  uint32_t bits = uint32_t(idx);
  float f = __uint_as_float(bits);
  uint8_t want = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
  uint8_t got = encode_e4m3(f);
  bool want_nan = (want & 0x7F) == 0x7F, got_nan = (got & 0x7F) == 0x7F;
  bool ok = want_nan ? got_nan : got == want;
  if (!ok && atomicAdd(mismatches, 1ULL) == 0) *first_bad = bits;
}

// ---------------------------------------------------------------------------------------

static float time_on(cudaStream_t s, const std::function<void()>& work, int reps = 10) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  work();
  CUDA_CHECK(cudaStreamSynchronize(s));
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; i++) {
    CUDA_CHECK(cudaEventRecord(a, s));
    work();
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&ms[i], a, b));
  }
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

int main() {
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L11");
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  // ---- A ----
  {
    std::printf("\nA. Moving 256 MB\n");
    const size_t bytes = size_t(256) << 20, n = bytes / 4;
    float* d;
    CUDA_CHECK(cudaMalloc(&d, bytes));
    std::vector<float> pageable(n, 1.f);
    float* pinned;
    CUDA_CHECK(cudaMallocHost(&pinned, bytes));
    for (size_t i = 0; i < n; i++) pinned[i] = 1.f;
    auto copy_ms = [&](const float* src) {      // host clock: a pageable copy is staged through the driver
      std::vector<float> ms;
      for (int rep = 0; rep < 6; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
        auto t1 = std::chrono::steady_clock::now();
        if (rep) ms.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2];
    };
    float tpage = copy_ms(pageable.data()), tpin = copy_ms(pinned);
    r.metric("pageable_h2d_gbs", gw::gbs(bytes, tpage), "GB/s");
    r.metric("pinned_h2d_gbs", gw::gbs(bytes, tpin), "GB/s");
    r.metric("pinned_speedup", tpage / tpin, "x");

    const int blocks = 4 * dev.sms;
    touch<<<blocks, 256, 0, s>>>(d, n);                  // warm-up: loads the kernel, outside any timing
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaGetLastError());
    auto once = [&](const std::function<void()>& work) {  // one run, timed on the stream
      cudaEvent_t a, b;
      CUDA_CHECK(cudaEventCreate(&a));
      CUDA_CHECK(cudaEventCreate(&b));
      CUDA_CHECK(cudaEventRecord(a, s));
      work();
      CUDA_CHECK(cudaEventRecord(b, s));
      CUDA_CHECK(cudaEventSynchronize(b));
      CUDA_CHECK(cudaGetLastError());
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      CUDA_CHECK(cudaEventDestroy(a));
      CUDA_CHECK(cudaEventDestroy(b));
      return ms;
    };
    int concurrent = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0));
    float* m;
    CUDA_CHECK(cudaMallocManaged(&m, bytes));
    auto host_init = [&] { for (size_t i = 0; i < n; i++) m[i] = 1.f; };   // the pages now live on the host
    host_init();
    float tfirst = once([&] { touch<<<blocks, 256, 0, s>>>(m, n); });
    float tresident = once([&] { touch<<<blocks, 256, 0, s>>>(m, n); });
    r.metric("managed_first_touch_ms", tfirst, "ms");
    r.metric("managed_resident_ms", tresident, "ms");
    if (concurrent) {
      host_init();
      float tpre = once([&] { prefetch_to_gpu(m, bytes, 0, s); touch<<<blocks, 256, 0, s>>>(m, n); });
      r.metric("managed_prefetched_ms", tpre, "ms (prefetch plus kernel)");
      r.metric("prefetch_speedup", tfirst / tpre, "x");
    } else {
      std::printf("  This GPU and OS don't migrate managed pages on demand (Windows or WSL): managed memory moves\n"
                  "  in bulk at each launch, and prefetching doesn't apply. Note it in the report and move on.\n");
    }
    CUDA_CHECK(cudaFree(m));
    CUDA_CHECK(cudaFreeHost(pinned));
    CUDA_CHECK(cudaFree(d));
  }

  // ---- B ----
  {
    std::printf("\nB. 2,048 tiny kernels\n");
    const int K = 2048;
    float* x;
    CUDA_CHECK(cudaMalloc(&x, 1024 * 4));
    cudaGraphExec_t g = capture_tiny(x, K, s);
    r.check("capture_tiny returns a graph", g != nullptr);
    float tdirect = time_on(s, [&] { for (int i = 0; i < K; i++) tiny<<<1, 32, 0, s>>>(x, i); });
    r.metric("direct_us_per_kernel", 1e3 * tdirect / K, "µs");
    if (g) {
      CUDA_CHECK(cudaMemsetAsync(x, 0, 1024 * 4, s));
      CUDA_CHECK(cudaGraphLaunch(g, s));
      std::vector<float> h(1024);
      CUDA_CHECK(cudaMemcpyAsync(h.data(), x, 1024 * 4, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      bool ok = true;
      for (float v : h) ok = ok && v == float(K / 1024);
      r.check("the graph runs every launch once", ok);
      float tgraph = time_on(s, [&] { CUDA_CHECK(cudaGraphLaunch(g, s)); });
      r.metric("graph_us_per_kernel", 1e3 * tgraph / K, "µs");
      r.metric("graph_speedup", tdirect / tgraph, "x");
      CUDA_CHECK(cudaGraphExecDestroy(g));
    }
    CUDA_CHECK(cudaFree(x));
  }

  // ---- C ----
  {
    std::printf("\nC. float to E4M3 on all 2^32 inputs\n");
    unsigned long long* bad;
    uint32_t* first;
    CUDA_CHECK(cudaMalloc(&bad, 8));
    CUDA_CHECK(cudaMalloc(&first, 4));
    CUDA_CHECK(cudaMemset(bad, 0, 8));
    const uint64_t chunk = uint64_t(1) << 28;          // 16 launches, each well under a display watchdog
    for (uint64_t base = 0; base < (uint64_t(1) << 32); base += chunk) {
      check_e4m3<<<unsigned(chunk / 256), 256>>>(base, bad, first);
      CUDA_CHECK_LAUNCH();
    }
    unsigned long long nbad = 0;
    uint32_t fb = 0;
    CUDA_CHECK(cudaMemcpy(&nbad, bad, 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fb, first, 4, cudaMemcpyDeviceToHost));
    if (nbad) {
      float f;
      std::memcpy(&f, &fb, 4);
      uint8_t want = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3), got = encode_e4m3(f);
      std::printf("  %llu mismatches; one of them: input %.9g (bits 0x%08x) wants 0x%02x (%g), got 0x%02x (%g)\n",
                  nbad, f, fb, want, decode_e4m3(want), got, decode_e4m3(got));
    }
    r.check("encode_e4m3 matches CUDA on all 2^32 inputs", nbad == 0);
    r.metric("e4m3_mismatches", double(nbad), "");
    CUDA_CHECK(cudaFree(bad));
    CUDA_CHECK(cudaFree(first));
  }

  CUDA_CHECK(cudaStreamDestroy(s));
  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
