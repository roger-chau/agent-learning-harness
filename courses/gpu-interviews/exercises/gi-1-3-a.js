GW.exercise({
  id: "gi-1-3-a",
  title: "Block scan with warp shuffles",
  file: "block_scan.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Write an inclusive prefix sum for a block of 256 threads. Use as few barriers as you can."</p>
<p>Each block of 256 threads scans its 256 elements (elements past n count as 0). Write a kernel and <code>runBlockScan(x, out, sums, n)</code>: <code>out[i]</code> is the inclusive scan of i's block up to i, <code>sums[b]</code> is block b's total, and it returns the stats. Requirements:</p>
<ul>
<li>Correct.</li>
<li>Each warp scans with <code>__shfl_up_sync</code> (Kogge–Stone over 5 steps), warps' totals combine through shared memory.</li>
<li>At most <strong>2 barriers</strong> per block, and no bank conflicts.</li>
</ul>`,
  starter: `
function scanKernel(x, out, sums, n) {
  // TODO
}

function runBlockScan(x, out, sums, n) {
  // TODO
}

function main() {
  const n = 600;
  const x = gpu.from(Array.from({ length: n }, () => 1));
  const out = gpu.alloc(n), sums = gpu.alloc(Math.ceil(n / 256));
  table(runBlockScan(x, out, sums, n));
  print(out.toArray().slice(250, 260), sums.toArray());
}
`,
  tests(t) {
    const run = t.fn("runBlockScan");
    for (const n of [1, 37, 256, 600, 4096]) {
      const xs = Array.from({ length: n }, (_, i) => ((i * 5) % 7) - 3);
      const nb = Math.ceil(n / 256);
      const x = t.gpu.from(xs), out = t.gpu.alloc(n), sums = t.gpu.alloc(nb);
      const s = run(x, out, sums, n);
      let bad = -1, acc = 0;
      for (let i = 0; i < n; i++) { if (i % 256 === 0) acc = 0; acc += xs[i]; if (out.data[i] !== acc) { bad = i; break; } }
      let badS = -1;
      for (let b = 0; b < nb; b++) { let w = 0; for (let i = 256 * b; i < Math.min(n, 256 * b + 256); i++) w += xs[i]; if (sums.data[b] !== w) { badS = b; break; } }
      t.check(`n = ${n}: scan correct`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      t.check(`n = ${n}: block totals`, badS < 0, `sums[${badS}] = ${sums.data[badS]}`);
      if (s && n === 4096) {
        t.check("warp scans use shuffles", s.warpOps >= 5 * s.warps, `${s.warpOps} warp ops`);
        t.check("at most 2 barriers per block", s.barriers <= 2 * s.warps, `${s.barriers / s.warps} barriers per block`);
        t.check("no bank conflicts", s.bankConflicts === 0, `${s.bankConflicts}`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> (1) Each warp does an inclusive Kogge–Stone scan: for d = 1, 2, 4, 8, 16, <code>y = __shfl_up_sync(full, v, d)</code>, and lanes with lane ≥ d add it. (2) Lane 31 writes the warp total to <code>shared</code>; barrier. (3) Warp 0 scans the 8 warp totals the same way (lanes ≥ 8 hold 0) and writes them back; barrier. (4) Each thread adds the exclusive prefix of earlier warps (the scanned total of warp w − 1) to its value. Thread 255 writes the block total. Two barriers, 5 + 5 shuffle steps.</p>
<p><strong>Work and depth.</strong> Kogge–Stone does O(n log n) additions in log n steps; Brent–Kung does O(n) in 2 log n. Within a warp the shuffles are free parallelism, so Kogge–Stone wins there. Across a large array, the work-efficient structure is reduce, then scan, then downsweep, or a single pass with decoupled look-back (CUB).</p>
<p><strong>Probes.</strong> Make it exclusive. (Shift by one with a shuffle, or subtract the element.) Scan 10⁸ elements. (Block scans, a scan of block totals, then a fix-up pass, or the single-pass decoupled look-back that reads each element once.) Segmented scan? (Carry a flag, and combine (f₁, v₁) ⊕ (f₂, v₂) = (f₁ | f₂, f₂ ? v₂ : v₁ + v₂).)</p>`,
});
