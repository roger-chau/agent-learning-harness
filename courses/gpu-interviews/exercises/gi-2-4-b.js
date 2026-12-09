GW.exercise({
  id: "gi-2-4-b",
  title: "One FlashAttention tile",
  file: "attention.js",
  timebox: 45,
  prompt: `
<p><strong>The question.</strong> "Write attention forward without materialising the score matrix. Walk me through the rescaling."</p>
<p>One head: Q is nq × 16, K and V are nk × 16, row-major; O = softmax(Q·Kᵀ / 4)·V (scale 1/√16). nq is a multiple of 16 and nk a multiple of 32. Write a kernel and <code>runAttention(Q, K, V, O, nq, nk)</code> returning the stats of one launch. Requirements:</p>
<ul>
<li>Correct to 10⁻⁵ (relative to the output's scale), including large scores.</li>
<li>Each block handles 16 queries and streams K and V in tiles of 32 keys through shared memory with an <strong>online softmax</strong>: global traffic at most 1.1 × 4·(nq·16 + (nq/16)·2·nk·16) bytes for loads plus the O writes. No scores go to global memory. (Requests count per lane: if all 32 lanes load the same query value, that's 32 requests.)</li>
</ul>`,
  starter: `
function attnKernel(Q, K, V, O, nq, nk) {
  // TODO
}

function runAttention(Q, K, V, O, nq, nk) {
  // TODO
}

function main() {
  const nq = 16, nk = 64;
  const Q = gpu.from(Array.from({ length: nq * 16 }, (_, i) => Math.sin(i)));
  const K = gpu.from(Array.from({ length: nk * 16 }, (_, i) => Math.cos(i)));
  const V = gpu.from(Array.from({ length: nk * 16 }, (_, i) => (i % 5) - 2));
  const O = gpu.alloc(nq * 16);
  table(runAttention(Q, K, V, O, nq, nk));
}
`,
  tests(t) {
    const run = t.fn("runAttention");
    for (const [nq, nk, scale] of [[16, 32, 1], [32, 96, 1], [64, 256, 8]]) {
      const Qs = Array.from({ length: nq * 16 }, (_, i) => scale * Math.sin(i * 0.37)), Ks = Array.from({ length: nk * 16 }, (_, i) => scale * Math.cos(i * 0.53)), Vs = Array.from({ length: nk * 16 }, (_, i) => Math.sin(i * 0.11));
      const Q = t.gpu.from(Qs), K = t.gpu.from(Ks), V = t.gpu.from(Vs), O = t.gpu.alloc(nq * 16);
      const s = run(Q, K, V, O, nq, nk);
      let e = 0;
      for (let q = 0; q < nq; q++) {
        const sc = []; for (let j = 0; j < nk; j++) { let d = 0; for (let c = 0; c < 16; c++) d += Q.data[q * 16 + c] * K.data[j * 16 + c]; sc.push(d / 4); }
        const m = Math.max(...sc), p = sc.map((v) => Math.exp(v - m)), z = p.reduce((a, b) => a + b, 0);
        for (let c = 0; c < 16; c++) { let o = 0; for (let j = 0; j < nk; j++) o += p[j] * V.data[j * 16 + c]; e = Math.max(e, Math.abs(O.data[q * 16 + c] - o / z)); }
      }
      t.check(`nq = ${nq}, nk = ${nk}, scores up to ~${(scale * scale * 4).toFixed(0)}: correct`, !!s && e <= 1e-5, !s ? "return the stats" : `max error ${e.toExponential(2)}`);
      if (s && nk === 256) {
        const limit = 1.1 * 4 * (nq * 16 + (nq / 16) * 2 * nk * 16) + 4 * nq * 16;
        t.check("K and V streamed once per 16 queries; no scores in global memory", s.bytesRequested <= limit, `${s.bytesRequested} bytes requested, limit ${Math.round(limit)}`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> One block per 16 queries, one warp per query. Each warp loads its query once (lane c reads element c) and spreads the 16 values to every lane with shuffles. It keeps a running max m, a running denominator l, and an accumulator o (lane c &lt; 16 holds output dimension c). For each tile of 32 keys: the block loads K and V (32 × 16 each) into shared memory, then lane j computes score sⱼ = q·kⱼ / 4. A shuffle max gives the tile max, and m′ = max(m, tile max). Lane j forms pⱼ = e^(sⱼ − m′). Every lane rescales: o ← o·e^(m − m′), l ← l·e^(m − m′) + Σp. Lane c adds Σⱼ pⱼ·V[j][c], taking pⱼ by shuffle. At the end, o / l.</p>
<p><strong>Why it works.</strong> softmax is exp(s − m) / Σ exp(s − m) for <em>any</em> m; using a running m and multiplying earlier partial sums by e^(m_old − m_new) changes the reference point without changing the result. The score matrix never exists in memory: per query block, K and V are read once, so traffic is O(N·d) per block instead of O(N²).</p>
<p><strong>Probes.</strong> The ladder to FlashAttention-2 and 3: put QKᵀ and PV on tensor cores (P stays in registers, since the accumulator layout matches the A operand layout, see <em>GPU Compilers</em> 8.1), parallelise over queries rather than heads, pipeline K/V loads, and on Hopper overlap the softmax of one tile with the MMAs of the next (warp specialisation). Causal masking? (Skip tiles entirely above the diagonal; mask inside the diagonal tile.) The backward pass? (Recompute P from Q, K and the saved m and l instead of storing it.)</p>`,
});
