GW.exercise({
  id: "gi-2-4-a",
  title: "Top-k per row with warp selection",
  file: "topk.js",
  timebox: 35,
  prompt: `
<p><strong>The question.</strong> "For sampling we need the top 8 logits of each row and their indices. Rows are 1,000 to 50,000 wide. Write it for one row per warp."</p>
<p>Write a kernel and <code>runTopK(x, idx, rows, cols, k)</code> (k ≤ 8 ≤ cols) that writes, for row r, <code>idx[r·k … r·k + k − 1]</code>: the indices of the k largest values, largest first, ties broken by the smaller index. Return the stats of one launch. Requirements:</p>
<ul>
<li>Correct, including ties.</li>
<li>One warp per row; each element read once: at most rows × (⌈cols/32⌉ + k) warp-level memory instructions.</li>
<li>Shuffles merge the lanes' candidates; no shared memory.</li>
</ul>`,
  starter: `
function topkKernel(x, idx, rows, cols, k) {
  // TODO
}

function runTopK(x, idx, rows, cols, k) {
  // TODO
}

function main() {
  const rows = 4, cols = 200, k = 5;
  const x = gpu.from(Array.from({ length: rows * cols }, (_, i) => Math.round(50 * Math.sin(i))));
  const idx = gpu.alloc(rows * k, "i32");
  table(runTopK(x, idx, rows, cols, k));
  print(idx.toArray());
}
`,
  tests(t) {
    const run = t.fn("runTopK");
    for (const [rows, cols, k, kind] of [[1, 8, 8, "ties"], [3, 40, 3, "ties"], [8, 1000, 8, "rand"], [5, 333, 5, "neg"]]) {
      const n = rows * cols;
      const xs = Array.from({ length: n }, (_, i) => kind === "ties" ? (i * 7) % 5 : kind === "neg" ? -((i * 31) % 97) : Math.round(10000 * Math.sin(i * 2.1)));
      const x = t.gpu.from(xs), idx = t.gpu.alloc(rows * k, "i32");
      const s = run(x, idx, rows, cols, k);
      let bad = -1;
      for (let r = 0; r < rows && bad < 0; r++) {
        const order = Array.from({ length: cols }, (_, c) => c).sort((a, b) => xs[r * cols + b] - xs[r * cols + a] || a - b);
        for (let j = 0; j < k; j++) if (idx.data[r * k + j] !== order[j]) { bad = r * k + j; break; }
      }
      t.check(`${rows} × ${cols}, k = ${k} (${kind}): correct`, bad < 0 && !!s, !s ? "return the stats" : `idx[${bad}] = ${idx.data[bad]}`);
      if (s && cols === 1000) {
        t.check("one warp per row, each element read once", s.warps === rows && s.memInstructions <= rows * (Math.ceil(cols / 32) + k), `${s.warps} warps, ${s.memInstructions} memory instructions`);
        t.check("shuffles, no shared memory", s.warpOps > 0 && s.sharedLoads + s.sharedStores === 0, `${s.warpOps} warp ops`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Each lane scans its strided elements once, keeping a sorted list of its best k (value, index) pairs: insertion into a list of at most 8. Then k rounds: every lane offers its current head (or −∞ if exhausted), the warp finds the best with a 5-step shuffle all-reduce on (value, index) using "larger value, then smaller index", lane 0 records the winner's index, and the lane that owned it advances its head. That's k·5·2 shuffles per row, independent of the row length.</p>
<p><strong>Probes.</strong> k = 1,000? (Lane lists get too big: use a radix select on the float bits (a histogram of the top bits to find the threshold, then a filtered pass), or a bitonic sort of a candidate set in shared memory.) Top-p (nucleus) sampling? (Sort or select by threshold, then a prefix sum of probabilities: scan reappears.) 50,000-wide rows at batch 1? (One warp per row leaves the GPU idle: split each row across a block or several blocks, then merge the partial top-ks.)</p>`,
});
