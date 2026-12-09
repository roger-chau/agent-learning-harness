GW.exercise({
  id: "gi-1-3-b",
  title: "Stable stream compaction",
  file: "compact.js",
  timebox: 35,
  prompt: `
<p><strong>The question.</strong> "Copy the positive elements of an array to the front of another, in their original order, and return how many there are. No atomics."</p>
<p>Write <code>runCompact(x, out, n, opts)</code> returning <code>{ count, stats }</code>, with <code>stats</code> the array of every launch's stats. Pass <code>opts</code> into each launch's configuration (the judge shuffles block order). You may do small amounts of work on the host between launches (reading a buffer's <code>.data</code>), as you would after a small copy. Requirements:</p>
<ul>
<li>Correct and <strong>stable</strong> (original order) for every block order.</li>
<li>No atomics; at most 3 launches.</li>
<li>Per-warp counts and offsets come from <code>__ballot_sync</code> and <code>__popc</code>, not from loops over lanes.</li>
</ul>`,
  starter: `
function runCompact(x, out, n, opts) {
  // TODO: return { count, stats: [...] }
}

function main() {
  const n = 1000;
  const x = gpu.from(Array.from({ length: n }, (_, i) => Math.sin(i)));
  const out = gpu.alloc(n);
  print(runCompact(x, out, n, {}).count);
}
`,
  tests(t) {
    const run = t.fn("runCompact");
    for (const n of [1, 50, 1000, 9000]) {
      const xs = Array.from({ length: n }, (_, i) => Math.round(100 * Math.sin(i * 1.7 + n)));
      const want = xs.filter((v) => v > 0);
      for (const opts of [{}, { blockOrder: "shuffle", seed: 7 }]) {
        const x = t.gpu.from(xs), out = t.gpu.alloc(n);
        const r = run(x, out, n, opts);
        if (!r || !Array.isArray(r.stats)) { t.check(`n = ${n}`, false, "return { count, stats: [...] }"); continue; }
        let bad = -1;
        for (let k = 0; k < want.length; k++) if (out.data[k] !== want[k]) { bad = k; break; }
        t.check(`n = ${n}${opts.blockOrder ? ", shuffled blocks" : ""}: ${want.length} kept, in order`, r.count === want.length && bad < 0, r.count !== want.length ? `count ${r.count}` : `out[${bad}] = ${out.data[bad]}, want ${want[bad]}`);
        if (n === 9000 && opts.blockOrder) {
          t.check("no atomics, at most 3 launches", r.stats.length <= 3 && r.stats.every((s) => s.atomics === 0), `${r.stats.length} launches`);
          t.check("ballots do the counting", r.stats.reduce((a, s) => a + s.warpOps, 0) >= Math.ceil(n / 32), `${r.stats.reduce((a, s) => a + s.warpOps, 0)} warp ops`);
        }
      }
    }
  },
  debrief: `
<p><strong>Model answer: count, scan, scatter.</strong> Launch 1: each warp computes <code>m = __ballot_sync(full, x[i] &gt; 0)</code> and lane 0 stores <code>__popc(m)</code> as the warp's count (or a block reduces its warps' counts). Then an exclusive scan of the counts, on the host for a few thousand values, or in one block. Launch 2: each thread with a positive element writes it to <code>base[warp] + __popc(m &amp; ((1 &lt;&lt; lane) − 1))</code>, the number of positive lanes before it. Order is preserved because every offset is computed from indices, never from arrival order.</p>
<p><strong>Why "no atomics".</strong> The usual quick answer, one <code>atomicAdd</code> per warp to reserve space, is fast but unstable: warps reserve in whatever order they run. Interviewers ask for stability to see whether you know the scan-based structure, and whether you can bring it down to one pass (decoupled look-back, as in CUB's <code>DeviceSelect</code>).</p>
<p><strong>Probes.</strong> Cost? (Read x twice and write the kept elements, unless the first pass is fused into the scan.) Many tiny arrays? (Batch them, with segmented offsets.) Partition instead of filter? (Write rejects from the back with the complementary mask: that's one step of a radix sort.)</p>`,
});
