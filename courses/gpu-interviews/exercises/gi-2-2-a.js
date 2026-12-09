GW.exercise({
  id: "gi-2-2-a",
  title: "Softmax: one read, one write",
  file: "softmax.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Row softmax over logits, rows up to 1,024 wide. How many times do you read the input?"</p>
<p>Write a kernel and <code>runSoftmax(x, y, rows, cols)</code> returning the stats of one launch. Requirements:</p>
<ul>
<li>Correct to 10⁻⁶ (relative), and <strong>numerically stable</strong>: logits as large as 1,000 must not overflow.</li>
<li><strong>One warp per row</strong>; each element is read from global memory <strong>once</strong> and written once: at most rows × 2⌈cols/32⌉ warp-level memory instructions (keep the row in registers).</li>
<li>Max and sum combine with shuffles; no shared memory.</li>
</ul>`,
  starter: `
function softmaxKernel(x, y, rows, cols) {
  // TODO
}

function runSoftmax(x, y, rows, cols) {
  // TODO
}

function main() {
  const rows = 8, cols = 100;
  const x = gpu.from(Array.from({ length: rows * cols }, (_, i) => Math.sin(i) * 5));
  const y = gpu.alloc(rows * cols);
  table(runSoftmax(x, y, rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runSoftmax");
    for (const [rows, cols, scale] of [[1, 1, 1], [3, 33, 3], [16, 1024, 1000], [40, 300, 20]]) {
      const n = rows * cols, xs = Array.from({ length: n }, (_, i) => scale * Math.sin(i * 0.37));
      const x = t.gpu.from(xs), y = t.gpu.alloc(n);
      const s = run(x, y, rows, cols);
      let bad = -1;
      for (let r = 0; r < rows && bad < 0; r++) {
        const row = xs.slice(r * cols, (r + 1) * cols).map(Math.fround), m = Math.max(...row);
        const e = row.map((v) => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0);
        for (let c = 0; c < cols; c++) { const w = e[c] / z, g = y.data[r * cols + c]; if (!(Math.abs(g - w) <= 1e-6 * Math.max(w, 1e-30) + 1e-12)) { bad = r * cols + c; break; } }
      }
      t.check(`${rows} × ${cols}, logits up to ${scale}: correct`, bad < 0 && !!s, !s ? "return the stats" : `y[${bad}] = ${y.data[bad]}`);
      if (s && cols === 1024) {
        t.check("one warp per row", s.warps === rows, `${s.warps} warps`);
        t.check("one read and one write per element", s.memInstructions <= rows * 2 * Math.ceil(cols / 32), `${s.memInstructions} memory instructions, budget ${rows * 2 * Math.ceil(cols / 32)}`);
        t.check("shuffles, no shared memory", s.warpOps >= 10 * rows && s.sharedLoads + s.sharedStores === 0, `${s.warpOps} warp ops`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Lane l loads elements l, l + 32, … into a local array (32 values at 1,024 columns), takes their max, and the warp all-reduces it with <code>__shfl_xor_sync</code> (so every lane has it). Each lane then computes exp(v − max) in place and sums them, a second all-reduce gives Z, and each lane writes vᵢ / Z. One read, one write: 8 bytes per element, the minimum.</p>
<p><strong>Online softmax.</strong> When the row doesn't fit in registers, compute (max, sum) in one streaming pass with the update m′ = max(m, x), s′ = s·e^(m − m′) + e^(x − m′), then a second pass writes. That's two reads instead of three, and the same combine merges partial (m, s) pairs across warps or blocks. FlashAttention is this idea applied to QKᵀ (drill 2.4b).</p>
<p><strong>Probes.</strong> Where's the time? (Memory-bound: 8 bytes per element. At 32 values per lane, register pressure is the risk.) Rows of 128K? (A block or several blocks per row, online partials, then a combine.) Fuse with scaling and masking? (Yes: apply both while the row is in registers.) FP16 logits? (Load as FP16, compute in FP32.)</p>`,
});
