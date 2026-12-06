GW.exercise({
  id: "gi-2-1-b",
  title: "Embedding lookup at full bandwidth",
  file: "embedding.js",
  timebox: 20,
  prompt: `
<p><strong>The question.</strong> "Gather rows of an embedding table by token id. The table is 50,000 × 512. Make it bandwidth-bound."</p>
<p>Write a kernel and <code>runGather(table, ids, out, nIds, dim)</code>: <code>out[i·dim + d] = table[ids[i]·dim + d]</code>. <code>dim</code> is a multiple of 4. Return the stats of one launch. Requirements:</p>
<ul>
<li>Correct, including repeated ids.</li>
<li><strong>One warp per row</strong>, with 16-byte accesses: at most 1.1 × 2·nIds·dim/128 + nIds/32 warp-level memory instructions.</li>
<li>≥ 95% of the bytes moved are requested (dim = 512).</li>
</ul>`,
  starter: `
function gatherKernel(table, ids, out, nIds, dim) {
  // TODO
}

function runGather(table, ids, out, nIds, dim) {
  // TODO
}

function main() {
  const rows = 100, dim = 64, nIds = 10;
  const emb = gpu.from(Array.from({ length: rows * dim }, (_, i) => i));
  const ids = gpu.from([3, 7, 7, 0, 99, 1, 2, 3, 4, 5], "i32");
  const out = gpu.alloc(nIds * dim);
  table(runGather(emb, ids, out, nIds, dim));
}
`,
  tests(t) {
    const run = t.fn("runGather");
    for (const [rows, dim, nIds] of [[10, 4, 1], [100, 12, 7], [1000, 512, 64]]) {
      const tbl = Array.from({ length: rows * dim }, (_, i) => (i * 7) % 1009);
      const idv = Array.from({ length: nIds }, (_, i) => (i * 37 + 11) % rows);
      if (nIds > 2) idv[2] = idv[1];
      const T = t.gpu.from(tbl), ids = t.gpu.from(idv, "i32"), out = t.gpu.alloc(nIds * dim);
      const s = run(T, ids, out, nIds, dim);
      let bad = -1;
      for (let i = 0; i < nIds && bad < 0; i++) for (let d = 0; d < dim; d++) if (out.data[i * dim + d] !== tbl[idv[i] * dim + d]) { bad = i * dim + d; break; }
      t.check(`${nIds} ids × ${dim}: correct`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      if (s && dim === 512) {
        t.check("one warp per row", s.warps === nIds, `${s.warps} warps for ${nIds} rows`);
        t.check("vectorised", s.memInstructions <= 1.1 * 2 * nIds * dim / 128 + nIds / 32 + 2 * nIds, `${s.memInstructions} memory instructions`);
        t.check("≥ 95% of bytes requested", s.bytesRequested / s.bytesMoved >= 0.95, `${(100 * s.bytesRequested / s.bytesMoved).toFixed(1)}%`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Warp i reads <code>ids[i]</code> once (every lane reads the same address: one broadcast transaction), then its lanes copy the row with <code>ldg4</code>/<code>stg4</code> at stride 128 floats. The cost is 2 × dim × 4 bytes per id: for 512-wide FP32 rows, 4 KB per token.</p>
<p><strong>Probes.</strong> Repeated ids? (Correct as is, and repeats hit L2. A training backward pass is the hard direction: scatter-add of gradients, with atomics or a sort by id.) Rows of 64 FP16 values? (128 bytes per row: one warp is too wide, so use 8 lanes per row.) Can you fuse it? (Into the first layer: add position embeddings and apply a LayerNorm while the row is in registers.)</p>`,
});
