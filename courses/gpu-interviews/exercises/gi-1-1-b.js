GW.exercise({
  id: "gi-1-1-b",
  title: "A fused epilogue in one pass",
  file: "epilogue.js",
  timebox: 20,
  prompt: `
<p><strong>The question.</strong> "After a GEMM we run three kernels: add a bias per column, ReLU, add a residual. Make it one kernel and tell me how much faster it is."</p>
<p>Write <code>epilogue(x, bias, res, out, rows, cols)</code> computing <code>out[r·cols + c] = max(0, x[r·cols + c] + bias[c]) + res[r·cols + c]</code>, and <code>runEpilogue(x, bias, res, out, rows, cols)</code> returning the stats of a single launch. <code>cols</code> is a multiple of 4.</p>
<ul>
<li>Correct on every shape tested.</li>
<li>Vectorised: at most 1.1 × 4·rows·cols/128 warp-level memory instructions (three reads and a write per element, four elements per access).</li>
<li>DRAM traffic within 5% of the minimum: 12 bytes per element, plus the bias once.</li>
</ul>
<p>Then answer for yourself: how many bytes did the three-kernel version move?</p>`,
  starter: `
function epilogue(x, bias, res, out, rows, cols) {
  // TODO
}

function runEpilogue(x, bias, res, out, rows, cols) {
  // TODO
}

function main() {
  const rows = 64, cols = 256, n = rows * cols;
  const x = gpu.from(Array.from({ length: n }, (_, i) => (i % 9) - 4));
  const b = gpu.from(Array.from({ length: cols }, (_, i) => i % 3));
  const r = gpu.from(Array.from({ length: n }, () => 1));
  const out = gpu.alloc(n);
  table(runEpilogue(x, b, r, out, rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runEpilogue");
    for (const [rows, cols] of [[1, 4], [3, 12], [64, 256], [128, 512]]) {
      const n = rows * cols;
      const xs = Array.from({ length: n }, (_, i) => ((i * 7) % 11) - 5), bs = Array.from({ length: cols }, (_, i) => (i % 5) - 2), rs = Array.from({ length: n }, (_, i) => i % 3);
      const x = t.gpu.from(xs), b = t.gpu.from(bs), r = t.gpu.from(rs), out = t.gpu.alloc(n);
      const s = run(x, b, r, out, rows, cols);
      let bad = -1;
      for (let i = 0; i < n; i++) { const w = Math.max(0, xs[i] + bs[i % cols]) + rs[i]; if (out.data[i] !== w) { bad = i; break; } }
      t.check(`${rows} × ${cols}: correct`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      if (s && rows === 128) {
        t.check("vectorised", s.memInstructions <= 1.1 * 4 * n / 128, `${s.memInstructions} memory instructions (vectorised: about ${4 * n / 128})`);
        const ideal = 12 * n + 4 * cols;
        t.check("DRAM bytes within 5% of the minimum", s.dramBytes <= 1.05 * ideal, `${s.dramBytes} bytes, minimum ${ideal}`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> One thread per group of four columns, grid-stride over groups: <code>ldg4</code> x, bias (at index c) and res, combine, <code>stg4</code> out. The bias is 4·cols bytes and stays in L2, so DRAM sees 12 bytes per element.</p>
<p><strong>The number they want.</strong> Three separate kernels read and write the whole tensor each time: bias add (read x, write t₁), ReLU (read t₁, write t₂), residual (read t₂ and res, write out), so 7 × 4 = 28 bytes per element against 12: about 2.3× less traffic, so about 2.3× faster for a memory-bound epilogue, plus two launches saved. Even better: fuse it into the GEMM's epilogue, where x never leaves registers and the traffic is 8 bytes per element (res in, out back).</p>
<p><strong>Probes.</strong> What if cols isn't a multiple of 4? (Scalar tail per row, or pad the leading dimension.) What changes for BF16? (Twice as many elements per 16-byte access; accumulate in FP32.)</p>`,
});
