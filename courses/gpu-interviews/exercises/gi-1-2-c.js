GW.exercise({
  id: "gi-1-2-c",
  title: "A reduction that gives the same bits every run",
  file: "det_sum.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Our training loss differs in the last digits between identical runs. The culprit is a sum done with atomics. Make it bitwise reproducible without losing much speed."</p>
<p>Write <code>runDetSum(x, n, opts)</code>, which returns <code>{ sum, stats }</code>: the total as a number, and an array with the stats of every launch you made. Pass <code>opts</code> into each launch's configuration (<code>{ grid, block, ...opts }</code>): the judge uses it to run blocks in shuffled orders, as hardware may. Requirements:</p>
<ul>
<li>The sum is within 10⁻⁴ (relative) of the exact sum, and <strong>bitwise identical</strong> for every block order.</li>
<li>No atomics in any launch; at most two launches.</li>
<li>The first pass uses at most 4 blocks per SM.</li>
</ul>`,
  starter: `
function runDetSum(x, n, opts) {
  // TODO: return { sum, stats: [stats of each launch] }
}

function main() {
  const n = 50000;
  const x = gpu.from(Array.from({ length: n }, (_, i) => Math.sin(i) * 10 ** (i % 7)));
  print(runDetSum(x, n, {}).sum);
}
`,
  tests(t) {
    const run = t.fn("runDetSum"), sms = t.gpu.spec.sms;
    for (const n of [1, 1000, 40000]) {
      const xs = Array.from({ length: n }, (_, i) => Math.fround(Math.sin(i * 0.7) * 10 ** ((i * 3) % 7)));
      const exact = xs.reduce((a, b) => a + b, 0);
      const x = t.gpu.from(xs);
      const results = [];
      let ok = true, detail = "";
      for (const opts of [{}, { blockOrder: "shuffle", seed: 1 }, { blockOrder: "shuffle", seed: 99 }, { blockOrder: "shuffle", seed: 12345 }]) {
        const r = run(x, n, opts);
        if (!r || typeof r.sum !== "number" || !Array.isArray(r.stats)) { ok = false; detail = "return { sum, stats: [...] }"; break; }
        results.push(r);
      }
      if (!ok) { t.check(`n = ${n}`, false, detail); continue; }
      const scale = xs.reduce((a, b) => a + Math.abs(b), 0);
      t.check(`n = ${n}: accurate`, Math.abs(results[0].sum - exact) <= 1e-4 * scale, `got ${results[0].sum}, exact ${exact}`);
      t.check(`n = ${n}: identical bits under shuffled block orders`, results.every((r) => Object.is(r.sum, results[0].sum)), results.map((r) => r.sum).join(" vs "));
      const st = results[1].stats;
      t.check(`n = ${n}: no atomics, at most two launches`, st.length >= 1 && st.length <= 2 && st.every((s) => s.atomics === 0), `${st.length} launches, ${st.map((s) => s.atomics).join("+")} atomics`);
      if (n === 40000) t.check("first pass: at most 4 blocks per SM", st[0].blocks <= 4 * sms, `${st[0].blocks} blocks`);
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Pass 1: a fixed grid of G blocks, each reducing a fixed slice (a grid-stride loop whose order depends only on its indices) with a fixed tree, writing its partial to <code>partial[blockIdx.x]</code>. Pass 2: one block reduces the G partials with the same fixed tree. Every addition happens in an order that depends only on indices, never on timing, so the bits are the same every run. The cost is a second tiny launch and G words of traffic.</p>
<p><strong>The deeper point.</strong> Floating-point addition isn't associative, so "deterministic" means "the same order every time", not "exact". It also means "the same G": change the grid size with the GPU model and the bits change. Libraries offer deterministic modes for this reason, often a little slower. If exactness across configurations matters, accumulate in higher precision or use compensated (Kahan) or integer-based (fixed-point) sums.</p>
<p><strong>Probes.</strong> Can a single launch be deterministic? (Yes: the last block to finish, detected with an atomic counter, reduces the partials in index order. The atomic only counts; it doesn't add floats.) Why did the training loss differ? (Atomics in a reduction or in a backward scatter, or a cuDNN or cuBLAS algorithm choice that changes between runs.)</p>`,
});
