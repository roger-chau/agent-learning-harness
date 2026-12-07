// Lab 16: Capstone II in CUDA: paged decode attention.
//
// The judged problem paged-decode is the specification: each sequence's one new query token attends to the
// keys and values in that sequence's pages of a paged cache, with grouped-query attention, an optional
// sliding window and optional logit soft-capping, and returns the output and the log-sum-exp of the
// attended scores. Here you write the kernel a serving engine runs on it: FP16 cache and queries, FP32
// arithmetic, any batch of sequences of any lengths, at the bandwidth floor (Chapter 14.1).
#include "gw.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// The cache holds num_blocks physical blocks. Element i of the key in slot j (0 ≤ j < block_size) of KV head
// kh in block p is k_cache[((p·Hkv + kh)·block_size + j)·D + i], and likewise for values. Token t of sequence
// b is in block block_tables[b·max_blocks + t / block_size], slot t % block_size; entries after the last
// block a sequence needs are −1. Blocks can be shared between sequences, and slots past a sequence's length
// hold unrelated data. Query head h reads KV head h / (Hq / Hkv).
struct DecodeArgs {
  const __half* q;          // [B][Hq][D]
  const __half* k_cache;    // [num_blocks][Hkv][block_size][D]
  const __half* v_cache;    // [num_blocks][Hkv][block_size][D]
  const int* block_tables;  // [B][max_blocks]
  const int* seq_lens;      // [B], each at least 1
  int B, Hq, Hkv, block_size, max_blocks;
  int window;     // 0: every token; otherwise the last `window` tokens (t ≥ seq_len − window)
  float scale;    // s = scale · (q · k)
  float softcap;  // if > 0: s ← softcap · tanh(s / softcap)
  float* o;       // [B][Hq][D]: Σ exp(s_t − lse) · v_t over the attended tokens
  float* lse;     // [B][Hq]: ln Σ exp(s_t) over the attended tokens
};

// Yours: o and lse for every (sequence, query head), for D = 64 and D = 128. host_seq_lens is a copy of
// seq_lens on the host, as a serving engine's scheduler has it, for planning splits; workspace is
// workspace_bytes of device memory for split partials. Everything runs on `stream`. The stub does nothing.
// Chapter 14.1's design: one block per (sequence, KV head, split) holding all of the KV head's query heads,
// so that each K and V row is read once; 16-byte loads with several in flight; an online softmax; enough
// splits to fill the GPU when the batch is small and the sequences long; and the exact merge of the splits
// by their log-sum-exps.
template <int D>
void paged_decode(const DecodeArgs& a, const int* host_seq_lens, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  // TODO
}

// ---------------------------------------------------------------------------------------
// The harness: problem instances and the specification in double precision (host only).
// ---------------------------------------------------------------------------------------
static uint16_t f2h(float f) {  // FP32 to FP16 bits, rounding to nearest even
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int exp = int((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFFu;
  if ((x & 0x7FFFFFFFu) == 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    man |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) h++;
    return uint16_t(sign | h);
  }
  uint32_t h = (uint32_t(exp) << 10) | (man >> 13);
  const uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
  return uint16_t(sign | h);
}

static float h2f(uint16_t h) {  // FP16 bits to FP32, exactly
  const uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
  if (exp == 0) {
    const float f = std::ldexp(float(man), -24);
    return sign ? -f : f;
  }
  const uint32_t x = exp == 31 ? (sign | 0x7F800000u | (man << 13)) : (sign | ((exp - 15 + 127) << 23) | (man << 13));
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

struct Config {
  const char* name;
  int D, B, Hq, Hkv, bs, window;
  float softcap;
  std::vector<int> lens;
  int shared_blocks;   // the first shared_blocks blocks of every sequence are the same physical blocks
  const char* metric;  // timed and reported under this name, or nullptr
};

struct Instance {
  Config c;
  int max_blocks = 0, num_blocks = 0;
  float scale = 0;
  std::vector<int> tables;
  std::vector<uint16_t> q, k, v;  // FP16 bits
};

static Instance make_instance(const Config& c, uint64_t seed) {
  Instance in;
  in.c = c;
  std::mt19937_64 rng(seed);
  std::vector<int> need(c.B);
  int fresh = 0;
  for (int b = 0; b < c.B; b++) {
    need[b] = (c.lens[b] + c.bs - 1) / c.bs;
    in.max_blocks = std::max(in.max_blocks, need[b]);
    fresh += std::max(0, need[b] - c.shared_blocks);
  }
  in.max_blocks += 2;                           // every row of the table ends in −1 entries
  in.num_blocks = c.shared_blocks + fresh + 5;  // and a few blocks belong to no sequence
  std::vector<int> perm(in.num_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  in.tables.assign(size_t(c.B) * in.max_blocks, -1);
  int next = c.shared_blocks;
  for (int b = 0; b < c.B; b++)
    for (int j = 0; j < need[b]; j++) in.tables[size_t(b) * in.max_blocks + j] = j < c.shared_blocks ? perm[j] : perm[next++];
  auto fill = [&](std::vector<uint16_t>& x, size_t n, float mul) {
    uint16_t tab[2048];
    for (int i = 0; i < 2048; i++) tab[i] = f2h(mul * float(i - 1024) / 1024.f);  // exact in FP16
    x.resize(n);
    for (size_t i = 0; i < n; i += 5) {
      uint64_t bits = rng();
      for (size_t j = i; j < std::min(n, i + 5); j++, bits >>= 11) x[j] = tab[bits & 2047];
    }
  };
  fill(in.q, size_t(c.B) * c.Hq * c.D, 4.f);  // larger queries spread the scores, so the softmax isn't flat
  fill(in.k, size_t(in.num_blocks) * c.Hkv * c.bs * c.D, 1.f);
  fill(in.v, size_t(in.num_blocks) * c.Hkv * c.bs * c.D, 1.f);
  in.scale = 1.f / std::sqrt(float(c.D));
  return in;
}

// The specification, in double precision.
static void reference(const Instance& in, std::vector<double>& o, std::vector<double>& lse) {
  const Config& c = in.c;
  const int D = c.D, group = c.Hq / c.Hkv;
  static std::vector<float> H2F;
  if (H2F.empty()) {
    H2F.resize(65536);
    for (int u = 0; u < 65536; u++) H2F[u] = h2f(uint16_t(u));
  }
  o.assign(size_t(c.B) * c.Hq * D, 0.0);
  lse.assign(size_t(c.B) * c.Hq, 0.0);
  std::vector<double> s, qd(D);
  for (int b = 0; b < c.B; b++) {
    const int len = c.lens[b], t0 = c.window ? std::max(0, len - c.window) : 0;
    auto row = [&](int t, int kh) {
      return ((size_t(in.tables[size_t(b) * in.max_blocks + t / c.bs]) * c.Hkv + kh) * c.bs + t % c.bs) * D;
    };
    for (int h = 0; h < c.Hq; h++) {
      const int kh = h / group;
      for (int i = 0; i < D; i++) qd[i] = H2F[in.q[(size_t(b) * c.Hq + h) * D + i]];
      s.assign(len - t0, 0.0);
      double m = -INFINITY;
      for (int t = t0; t < len; t++) {
        const size_t r = row(t, kh);
        double dot = 0;
        for (int i = 0; i < D; i++) dot += qd[i] * H2F[in.k[r + i]];
        double sc = double(in.scale) * dot;
        if (c.softcap > 0) sc = c.softcap * std::tanh(sc / c.softcap);
        s[t - t0] = sc, m = std::max(m, sc);
      }
      double sum = 0;
      for (double x : s) sum += std::exp(x - m);
      const double L = m + std::log(sum);
      lse[size_t(b) * c.Hq + h] = L;
      double* out = &o[(size_t(b) * c.Hq + h) * D];
      for (int t = t0; t < len; t++) {
        const size_t r = row(t, kh);
        const double p = std::exp(s[t - t0] - L);
        for (int i = 0; i < D; i++) out[i] += p * H2F[in.v[r + i]];
      }
    }
  }
}

// Values outside the tolerance (NaN counts as outside): |Δlse| ≤ 1e-4 + 1e-5·|lse| and |Δo| ≤ 2e-4 + 2e-3·|o|.
static size_t count_bad(const std::vector<double>& o_ref, const std::vector<double>& lse_ref, const std::vector<float>& o,
                        const std::vector<float>& lse) {
  size_t bad = 0;
  for (size_t i = 0; i < lse.size(); i++) bad += !(std::fabs(lse[i] - lse_ref[i]) <= 1e-4 + 1e-5 * std::fabs(lse_ref[i]));
  for (size_t i = 0; i < o.size(); i++) bad += !(std::fabs(o[i] - o_ref[i]) <= 2e-4 + 2e-3 * std::fabs(o_ref[i]));
  return bad;
}

// The bytes a decoding step must move: the attended K and V rows once each, the queries and the outputs.
static double bytes_moved(const Config& c) {
  double tokens = 0;
  for (int len : c.lens) tokens += c.window ? std::min(len, c.window) : len;
  return tokens * c.Hkv * c.D * 2 * 2 + double(c.B) * c.Hq * c.D * 2 + double(c.B) * c.Hq * (c.D + 1) * 4;
}

static std::vector<Config> configs() {
  std::vector<int> batch(64);
  std::mt19937 g(16);
  std::lognormal_distribution<double> ln(std::log(1000.0), 1.0);  // a long tail of long contexts
  for (int& len : batch) len = std::max(1, std::min(16384, int(ln(g))));
  return {
      {"MHA, D = 64, short sequences", 64, 3, 4, 4, 16, 0, 0.f, {1, 15, 33}, 0, nullptr},
      {"GQA 8:1, D = 128, block edges", 128, 5, 32, 4, 16, 0, 0.f, {1, 16, 17, 255, 1000}, 0, nullptr},
      {"window 128, soft-cap 2, blocks of 32", 128, 4, 16, 2, 32, 128, 2.f, {5, 100, 700, 3000}, 0, nullptr},
      {"MQA, window 5", 64, 4, 8, 1, 16, 5, 0.f, {3, 5, 6, 40}, 0, nullptr},
      {"a shared 20-block prefix, window 1000", 64, 6, 8, 2, 16, 1000, 0.f, {320, 777, 1500, 2048, 3333, 5000}, 20, nullptr},
      {"one sequence of 32,768 tokens", 128, 1, 32, 8, 16, 0, 0.f, {32768}, 0, "long"},
      {"64 sequences of mixed lengths (98,198 tokens)", 128, 64, 32, 8, 16, 0, 0.f, batch, 0, "batch"},
  };
}

int main() {
  gw::Device dev = gw::device_info();
  gw::print_device(dev);
  gw::Report r("L16");
  const size_t ws_bytes = size_t(256) << 20;
  void* ws;
  CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
  const std::vector<Config> cs = configs();
  for (size_t ci = 0; ci < cs.size(); ci++) {
    const Config& c = cs[ci];
    const Instance in = make_instance(c, 1600 + ci);
    std::vector<double> o_ref, lse_ref;
    reference(in, o_ref, lse_ref);
    const size_t no = o_ref.size(), nl = lse_ref.size();
    std::printf("\n%s: B = %d, Hq = %d, Hkv = %d, D = %d, blocks of %d\n", c.name, c.B, c.Hq, c.Hkv, c.D, c.bs);
    __half *dq, *dk, *dv;
    int *dt, *dl;
    float *dout, *dlse;
    CUDA_CHECK(cudaMalloc(&dq, in.q.size() * 2));
    CUDA_CHECK(cudaMalloc(&dk, in.k.size() * 2));
    CUDA_CHECK(cudaMalloc(&dv, in.v.size() * 2));
    CUDA_CHECK(cudaMalloc(&dt, in.tables.size() * 4));
    CUDA_CHECK(cudaMalloc(&dl, c.lens.size() * 4));
    CUDA_CHECK(cudaMalloc(&dout, no * 4));
    CUDA_CHECK(cudaMalloc(&dlse, nl * 4));
    CUDA_CHECK(cudaMemcpy(dq, in.q.data(), in.q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, in.k.data(), in.k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, in.v.data(), in.v.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt, in.tables.data(), in.tables.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dl, c.lens.data(), c.lens.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dout, 0xff, no * 4));  // NaN: anything left unwritten fails
    CUDA_CHECK(cudaMemset(dlse, 0xff, nl * 4));
    const DecodeArgs a{dq, dk, dv, dt, dl, c.B, c.Hq, c.Hkv, c.bs, in.max_blocks, c.window, in.scale, c.softcap, dout, dlse};
    auto run = [&] {
      if (c.D == 64) paged_decode<64>(a, c.lens.data(), ws, ws_bytes, 0);
      else paged_decode<128>(a, c.lens.data(), ws, ws_bytes, 0);
    };
    run();
    CUDA_CHECK_LAUNCH();
    std::vector<float> o(no), lse(nl);
    CUDA_CHECK(cudaMemcpy(o.data(), dout, no * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lse.data(), dlse, nl * 4, cudaMemcpyDeviceToHost));
    const size_t bad = count_bad(o_ref, lse_ref, o, lse);
    if (bad) std::printf("  %zu of %zu values are outside the tolerance\n", bad, no + nl);
    r.check(std::string(c.name) + ": correct", bad == 0);
    if (c.metric && bad == 0) {
      const float ms = gw::time_kernel(run);
      const double gbs = gw::gbs(bytes_moved(c), ms);
      r.metric(std::string(c.metric) + "_pct_peak", 100 * gbs / dev.peak_gbs, "% of peak bandwidth");
      r.metric(std::string(c.metric) + "_us", ms * 1e3, "us per decoding step");
    }
    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dt, (void*)dl, (void*)dout, (void*)dlse}) CUDA_CHECK(cudaFree(p));
  }
  CUDA_CHECK(cudaFree(ws));
  r.write(dev);
  return r.all_passed() ? 0 : 1;
}
