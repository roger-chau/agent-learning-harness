GW.exercise({
  id: "gi-1-3-c",
  title: "A 256-bin histogram under contention",
  file: "histogram.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Histogram the bytes of an image into 256 bins. What happens when the image is all one colour?"</p>
<p>Write a kernel and <code>runHistogram(data, bins, n)</code> (data is <code>u8</code>, bins is 256 <code>i32</code> starting at 0) that returns the stats of one launch. Requirements:</p>
<ul>
<li>Correct, on random data and on data that is all one value.</li>
<li>Each block <strong>privatises</strong> the histogram in shared memory, then merges it: at most 256 global atomics per block, and at most 4 blocks per SM.</li>
</ul>`,
  starter: `
function histKernel(data, bins, n) {
  // TODO
}

function runHistogram(data, bins, n) {
  // TODO
}

function main() {
  const n = 5000;
  const data = gpu.from(Array.from({ length: n }, (_, i) => (i * 31) % 256), "u8");
  const bins = gpu.alloc(256, "i32");
  table(runHistogram(data, bins, n));
}
`,
  tests(t) {
    const run = t.fn("runHistogram"), sms = t.gpu.spec.sms;
    for (const [n, kind] of [[1, "rand"], [700, "rand"], [20000, "rand"], [20000, "same"]]) {
      const xs = Array.from({ length: n }, (_, i) => kind === "same" ? 42 : (i * 2654435761 >>> 24) & 255);
      const want = new Array(256).fill(0); for (const v of xs) want[v]++;
      const data = t.gpu.from(xs, "u8"), bins = t.gpu.alloc(256, "i32");
      const s = run(data, bins, n);
      let bad = -1; for (let b = 0; b < 256; b++) if (bins.data[b] !== want[b]) { bad = b; break; }
      t.check(`n = ${n} (${kind}): correct`, bad < 0 && !!s, !s ? "return the stats" : `bin ${bad}: ${bins.data[bad]}, want ${want[bad]}`);
      if (s && n === 20000) {
        t.check(`${kind}: at most 4 blocks per SM`, s.blocks <= 4 * sms, `${s.blocks} blocks`);
        t.check(`${kind}: at most 256 global atomics per block`, s.globalAtomics <= 256 * s.blocks, `${s.globalAtomics} global atomics`);
        t.check(`${kind}: privatised in shared memory`, s.atomics > s.globalAtomics, "the per-element atomics should hit shared memory");
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Zero a <code>shared("h", 256, "i32")</code> array (one bin per thread with 256 threads), barrier, grid-stride over the data doing <code>atomicAdd(h, v, 1)</code>, barrier, then each thread adds its bin to global memory if it's non-zero. Global traffic drops from n atomics to at most 256 per block.</p>
<p><strong>The contention question.</strong> All-one-colour data sends every atomic to one address. Shared-memory atomics on one address serialise within a warp, so the warp's 32 updates take 32 times as long (the simulator's <code>atomicSerialization</code> shows it). Fixes: aggregate within the warp first (<code>__match_any_sync</code> on recent hardware groups lanes with equal values; or <code>__ballot_sync</code> per value for few bins), or keep several sub-histograms per block, each warp updating its own copy, and add them at the end.</p>
<p><strong>Probes.</strong> 65,536 bins? (Too big for shared memory per block: privatise per warp in registers for very skewed data, sort and run-length encode, or use global atomics with a two-level scheme.) Floating-point histograms of values? (Compute the bin index first; watch NaNs and edges.)</p>`,
});
