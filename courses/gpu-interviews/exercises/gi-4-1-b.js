GW.exercise({
  id: "gi-4-1-b",
  title: "Bug report: the kernel hangs for some sizes",
  file: "hang_bug.js",
  timebox: 15,
  prompt: `
<p><strong>The report.</strong> "<code>normalize</code> divides each element by its block's maximum absolute value. It works when n is a multiple of 256, and hangs otherwise."</p>
<p>Fix the bug while keeping one launch, 256 threads per block and a shared-memory tree. Every n must work.</p>`,
  starter: `
function normalize(x, y, n) {
  const s = shared("s", 256);
  const i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    s[threadIdx.x] = Math.abs(x[i]);
    __syncthreads();
    for (let d = 128; d > 0; d >>= 1) {
      if (threadIdx.x < d) s[threadIdx.x] = Math.max(s[threadIdx.x], s[threadIdx.x + d]);
      __syncthreads();
    }
    y[i] = s[0] ? x[i] / s[0] : 0;
  }
}

function runNormalize(x, y, n) {
  return gpu.launch(normalize, { grid: Math.ceil(n / 256), block: 256 }, x, y, n);
}

function main() {
  const n = 300;
  const x = gpu.from(Array.from({ length: n }, (_, i) => Math.sin(i)));
  const y = gpu.alloc(n);
  table(runNormalize(x, y, n));
}
`,
  tests(t) {
    const run = t.fn("runNormalize");
    for (const n of [256, 1, 300, 1000]) {
      const xs = Array.from({ length: n }, (_, i) => Math.round(100 * Math.sin(i * 1.1)));
      const x = t.gpu.from(xs), y = t.gpu.alloc(n);
      let s = null, err = "";
      try { s = run(x, y, n); } catch (e) { err = e.message.slice(0, 120); }
      let bad = -1;
      if (s) for (let i = 0; i < n; i++) {
        const b = Math.floor(i / 256); let m = 0; for (let j = 256 * b; j < Math.min(n, 256 * b + 256); j++) m = Math.max(m, Math.abs(xs[j]));
        const w = m ? xs[i] / m : 0; if (Math.abs(y.data[i] - w) > 1e-6) { bad = i; break; }
      }
      t.check(`n = ${n}: runs and is correct`, !!s && bad < 0, err || (!s ? "return the stats" : `y[${bad}] = ${y.data[bad]}`));
    }
  },
  debrief: `
<p><strong>The bug.</strong> <code>__syncthreads()</code> inside <code>if (i &lt; n)</code>. In the last block, threads past n skip the barrier, so the others wait forever (on real hardware, behaviour is undefined: a hang, or silently wrong results). The fix: every thread executes every barrier. Load 0 (the identity of max-abs) for out-of-range threads, run the tree for all threads, and guard only the final store.</p>
<p><strong>Rule to state in the interview.</strong> Barriers must be reached by all threads of the block, the same number of times, in the same order; conditions around them must be uniform across the block. The same applies to <code>__syncwarp</code> and the <code>_sync</code> shuffles across their mask.</p>
<p><strong>Probes.</strong> How do you debug a hang on a real GPU? (cuda-gdb to see where warps are parked; compute-sanitizer's synccheck reports divergent barriers.) Can an early <code>return</code> before a barrier ever be safe? (Only if the whole block returns together.)</p>`,
});
