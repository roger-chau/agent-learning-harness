GW.exercise({
  id: "gi-4-1-c",
  title: "Bug report: correct, but 8× slower than a copy",
  file: "slow_bug.js",
  timebox: 15,
  prompt: `
<p><strong>The report.</strong> "<code>scaleRows</code> multiplies each row of a rows × cols matrix by a per-row factor. It's correct, but it runs at a fraction of copy bandwidth."</p>
<p>Make it coalesced (≥ 95% of bytes moved are requested at 256 × 256) without changing its output. Keep a 2-D launch.</p>`,
  starter: `
function scaleRows(a, f, out, rows, cols) {
  const r = blockIdx.x * blockDim.x + threadIdx.x;
  const c = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < rows && c < cols) out[r * cols + c] = a[r * cols + c] * f[r];
}

function runScaleRows(a, f, out, rows, cols) {
  return gpu.launch(scaleRows, { grid: { x: Math.ceil(rows / 32), y: Math.ceil(cols / 8) }, block: { x: 32, y: 8 } }, a, f, out, rows, cols);
}

function main() {
  const rows = 64, cols = 64;
  const a = gpu.from(Array.from({ length: rows * cols }, (_, i) => i % 5));
  const f = gpu.from(Array.from({ length: rows }, (_, i) => i));
  table(runScaleRows(a, f, gpu.alloc(rows * cols), rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runScaleRows");
    for (const [rows, cols] of [[1, 1], [7, 50], [256, 256]]) {
      const as = Array.from({ length: rows * cols }, (_, i) => (i * 3) % 7), fs = Array.from({ length: rows }, (_, i) => (i % 4) - 1);
      const a = t.gpu.from(as), f = t.gpu.from(fs), out = t.gpu.alloc(rows * cols);
      const s = run(a, f, out, rows, cols);
      let bad = -1; for (let i = 0; i < rows * cols; i++) if (out.data[i] !== as[i] * fs[Math.floor(i / cols)]) { bad = i; break; }
      t.check(`${rows} × ${cols}: correct`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      if (s && rows === 256) t.check("coalesced (≥ 95%)", s.bytesRequested / s.bytesMoved >= 0.95, `${(100 * s.bytesRequested / s.bytesMoved).toFixed(1)}%`);
    }
  },
  debrief: `
<p><strong>The bug.</strong> threadIdx.x, the index that varies fastest within a warp, is mapped to rows, so the 32 lanes of a warp touch 32 different rows: 32 sectors per access for 4 useful bytes each. Map x to columns and y to rows (and swap the grid dimensions) so a warp walks along a row.</p>
<p><strong>How you'd find it.</strong> Nsight Compute's memory workload analysis shows sectors per request near 32 instead of 4 for 4-byte loads, and the source view attributes the uncoalesced accesses to the line. The rule: the fastest-varying thread index should index the contiguous dimension.</p>
<p><strong>Probes.</strong> The per-row factor f[r] is now the same for all lanes of a warp: is that a problem? (No: a broadcast, one transaction.) What if the matrix were column-major? (Then mapping x to rows would be right: the rule is about memory order, not names.)</p>`,
});
