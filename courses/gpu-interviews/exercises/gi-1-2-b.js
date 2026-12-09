GW.exercise({
  id: "gi-1-2-b",
  title: "Row argmax, one warp per row",
  file: "argmax.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "For each row of a logits matrix, return the index of the largest value; ties go to the smallest index. Rows are a few thousand wide."</p>
<p>Write a kernel and <code>runArgmax(x, idx, rows, cols)</code> that writes <code>idx[r]</code> for every row and returns the stats. Requirements:</p>
<ul>
<li>Correct, including ties and negative values.</li>
<li><strong>One warp per row</strong>, lanes striding along the row so loads are coalesced (≥ 90% efficiency when cols is a multiple of 32).</li>
<li>The warp combines its candidates with <strong>shuffles</strong>, using no shared memory at all.</li>
</ul>`,
  starter: `
function argmaxKernel(x, idx, rows, cols) {
  // TODO
}

function runArgmax(x, idx, rows, cols) {
  // TODO
}

function main() {
  const rows = 16, cols = 1000;
  const x = gpu.from(Array.from({ length: rows * cols }, (_, i) => Math.sin(i)));
  const idx = gpu.alloc(rows, "i32");
  table(runArgmax(x, idx, rows, cols));
  print(idx.toArray());
}
`,
  tests(t) {
    const run = t.fn("runArgmax");
    for (const [rows, cols, kind] of [[1, 1, "one"], [5, 7, "ties"], [33, 100, "neg"], [64, 1024, "rand"], [10, 333, "ties"]]) {
      const n = rows * cols;
      const xs = Array.from({ length: n }, (_, i) => kind === "ties" ? (i % 4) : kind === "neg" ? -((i * 37) % 101) : Math.round(1000 * Math.sin(i * 1.3)));
      const x = t.gpu.from(xs), idx = t.gpu.alloc(rows, "i32");
      const s = run(x, idx, rows, cols);
      let bad = -1;
      for (let r = 0; r < rows; r++) {
        let b = 0; for (let c = 1; c < cols; c++) if (xs[r * cols + c] > xs[r * cols + b]) b = c;
        if (idx.data[r] !== b) { bad = r; break; }
      }
      t.check(`${rows} × ${cols} (${kind}): correct`, bad < 0 && !!s, !s ? "return the stats" : `row ${bad}: got ${idx.data[bad]}`);
      if (s && cols === 1024) {
        t.check("one warp per row", s.warps === rows, `${s.warps} warps for ${rows} rows`);
        t.check("coalesced loads (≥ 90%)", s.bytesRequested / s.bytesMoved >= 0.9, `${(100 * s.bytesRequested / s.bytesMoved).toFixed(1)}%`);
        t.check("shuffles, no shared memory", s.warpOps >= 5 * rows && s.sharedLoads === 0 && s.sharedStores === 0, `${s.warpOps} warp ops, ${s.sharedLoads + s.sharedStores} shared accesses`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Warp w handles row w; lane l scans columns l, l + 32, … keeping its best value and index (strict greater-than keeps the earliest). Then five <code>__shfl_xor_sync</code> (or <code>down</code>) steps exchange both value and index; take the other candidate if its value is larger, or equal with a smaller index. Lane 0 writes the result.</p>
<p><strong>Why it's asked.</strong> It tests the reduction pattern with a payload and a tie rule: the combine must be associative and commutative for the tree to be correct, and "larger value, then smaller index" is. Getting ties wrong (keeping whichever arrived second) is the common failure.</p>
<p><strong>Probes.</strong> What if rows are 128K wide? (Several warps or blocks per row, then a second reduction across them, as in drill a.) What if there are 10⁶ rows of 8 values? (One warp per row wastes 24 lanes: use one thread per row, or a lane group of 8 per row with segmented shuffles.) How does this fuse into sampling? (Top-k next, in 2.4.)</p>`,
});
