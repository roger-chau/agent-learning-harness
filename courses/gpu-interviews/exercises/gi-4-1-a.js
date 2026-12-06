GW.exercise({
  id: "gi-4-1-a",
  title: "Bug report: the blur is wrong at tile edges",
  file: "blur_bug.js",
  timebox: 15,
  prompt: `
<p><strong>The report.</strong> "<code>blur3</code> averages each element with its two neighbours (clamping at the array's ends). Results are wrong, but only at some positions, and the wrong positions move when we change the block size."</p>
<p>The starter is the code from the report. Find the bug, fix it, and keep the design: shared-memory staging with a halo, 256 threads per block, every element read from global memory about once (at most 1.2 × n/32 + 2·blocks warp-level loads).</p>`,
  starter: `
function blur3(x, y, n) {
  const s = shared("s", 258);
  const i = blockIdx.x * blockDim.x + threadIdx.x, t = threadIdx.x + 1;
  s[t] = x[Math.min(i, n - 1)];
  if (threadIdx.x === 0) s[0] = x[Math.max(i - 1, 0)];
  if (threadIdx.x === blockDim.x - 1) s[t + 1] = x[Math.min(i + 1, n - 1)];
  if (i < n) y[i] = (s[t - 1] + s[t] + s[t + 1]) / 3;
}

function runBlur(x, y, n) {
  return gpu.launch(blur3, { grid: Math.ceil(n / 256), block: 256 }, x, y, n);
}

function main() {
  const n = 1000;
  const x = gpu.from(Array.from({ length: n }, (_, i) => i % 10));
  const y = gpu.alloc(n);
  table(runBlur(x, y, n));
}
`,
  tests(t) {
    const run = t.fn("runBlur");
    for (const n of [1, 5, 300, 4096]) {
      const xs = Array.from({ length: n }, (_, i) => (i * 7) % 13);
      const x = t.gpu.from(xs), y = t.gpu.alloc(n);
      const s = run(x, y, n);
      let bad = -1;
      for (let i = 0; i < n; i++) { const w = (xs[Math.max(i - 1, 0)] + xs[i] + xs[Math.min(i + 1, n - 1)]) / 3; if (Math.abs(y.data[i] - w) > 1e-5) { bad = i; break; } }
      t.check(`n = ${n}: correct`, bad < 0 && !!s, !s ? "return the stats" : `y[${bad}] = ${y.data[bad]}`);
      if (s && n === 4096) t.check("each element loaded about once", s.loads <= 1.2 * n / 32 + 2 * s.blocks + 4 * s.blocks, `${s.loads} warp-level loads`);
    }
  },
  debrief: `
<p><strong>The bug.</strong> A missing <code>__syncthreads()</code> between filling the shared tile and reading neighbours. Thread t reads s[t + 1], written by thread t + 1, which may not have run yet. On hardware, warps run in an unpredictable order, so the wrong values appear at warp boundaries and move with the configuration; in the simulator, threads run in order, so the read of a later thread's slot sees stale data deterministically.</p>
<p><strong>How you'd find it for real.</strong> <code>compute-sanitizer --tool racecheck</code> reports the shared-memory hazard with both source lines. The symptom pattern (errors at tile or warp edges that move with block size) is the classic signature of a missing barrier or a missing halo.</p>
<p><strong>Probes.</strong> Is <code>__syncwarp()</code> enough? (No: the neighbour can be in another warp.) Could you avoid shared memory? (Yes: three global loads per element hit L1 and L2; for a 3-point stencil that's often as fast. Shared staging pays off for wider stencils and 2-D tiles.)</p>`,
});
