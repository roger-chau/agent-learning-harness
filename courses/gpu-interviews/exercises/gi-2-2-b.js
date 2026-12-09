GW.exercise({
  id: "gi-2-2-b",
  title: "LayerNorm in one pass over the input",
  file: "layernorm.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Write LayerNorm forward. Then tell me why the textbook variance formula is dangerous."</p>
<p>Write a kernel and <code>runLayerNorm(x, gamma, beta, y, rows, cols, eps)</code>: <code>y = (x − mean) / sqrt(var + eps) · gamma + beta</code> per row, with the population variance. Return the stats of one launch. Requirements:</p>
<ul>
<li>Correct to 10⁻⁵ (relative), including rows with a large mean and a tiny spread.</li>
<li>One warp per row; x is read <strong>once</strong>: at most rows × 4⌈cols/32⌉ warp-level memory instructions (x, gamma and beta read, y written).</li>
<li>Statistics combine with shuffles; no shared memory.</li>
</ul>`,
  starter: `
function layerNormKernel(x, gamma, beta, y, rows, cols, eps) {
  // TODO
}

function runLayerNorm(x, gamma, beta, y, rows, cols, eps) {
  // TODO
}

function main() {
  const rows = 4, cols = 64;
  const x = gpu.from(Array.from({ length: rows * cols }, (_, i) => i % 7));
  const g = gpu.from(Array.from({ length: cols }, () => 1)), b = gpu.from(Array.from({ length: cols }, () => 0));
  const y = gpu.alloc(rows * cols);
  table(runLayerNorm(x, g, b, y, rows, cols, 1e-5));
}
`,
  tests(t) {
    const run = t.fn("runLayerNorm");
    for (const [rows, cols, offset] of [[1, 2, 0], [5, 50, 0], [16, 768, 1000], [8, 1024, 0]]) {
      const n = rows * cols;
      const xs = Array.from({ length: n }, (_, i) => Math.fround(offset + Math.sin(i * 0.91) * (offset ? 0.01 : 3)));
      const gs = Array.from({ length: cols }, (_, i) => 1 + (i % 3) * 0.1), bs = Array.from({ length: cols }, (_, i) => (i % 5) * 0.01);
      const x = t.gpu.from(xs), g = t.gpu.from(gs), b = t.gpu.from(bs), y = t.gpu.alloc(n);
      const eps = 1e-5;
      const s = run(x, g, b, y, rows, cols, eps);
      let bad = -1;
      for (let r = 0; r < rows && bad < 0; r++) {
        const row = xs.slice(r * cols, (r + 1) * cols), mu = row.reduce((a, c) => a + c, 0) / cols;
        const vr = row.reduce((a, c) => a + (c - mu) ** 2, 0) / cols;
        for (let c = 0; c < cols; c++) { const w = Math.fround((row[c] - mu) / Math.sqrt(vr + eps) * gs[c] + bs[c]), got = y.data[r * cols + c]; if (!(Math.abs(got - w) <= 1e-5 * Math.max(1, Math.abs(w)))) { bad = r * cols + c; break; } }
      }
      t.check(`${rows} × ${cols}${offset ? `, mean ≈ ${offset}` : ""}: correct`, bad < 0 && !!s, !s ? "return the stats" : `y[${bad}] = ${y.data[bad]}`);
      if (s && cols === 1024) {
        t.check("x read once (budget 4 accesses per element)", s.memInstructions <= rows * 4 * Math.ceil(cols / 32), `${s.memInstructions} memory instructions`);
        t.check("shuffles, no shared memory", s.warpOps >= 10 * rows && s.sharedLoads + s.sharedStores === 0, `${s.warpOps} warp ops`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Keep the row in registers as in the softmax drill. Reduce the sum for the mean, then reduce Σ(x − mean)² over the values already in registers: two all-reduces, no second global read, and no cancellation. Then each lane writes (x − mean)·rstd·γ + β.</p>
<p><strong>The danger.</strong> var = E[x²] − E[x]² subtracts two nearly equal large numbers when the mean is large relative to the spread: at mean 1,000 and standard deviation 0.01 in FP32, E[x²] ≈ 10⁶ has a spacing of 0.0625, so the variance of 10⁻⁴ is lost entirely and can even come out negative (then sqrt gives NaN). The fixes are a second pass over registers (as here), Welford's update when streaming, or Chan's pairwise combine across warps and blocks. (The simulator computes in double precision, so it won't show the failure: argue it, then demonstrate it in FP32 on a real GPU.)</p>
<p><strong>Probes.</strong> The backward pass? (Needs mean and rstd saved per row, and two row reductions: Σ dy·γ and Σ dy·γ·x̂.) RMSNorm? (Skip the mean: one reduction of x².) Fuse with a residual add and a cast? (Yes, in the same register pass.)</p>`,
});
