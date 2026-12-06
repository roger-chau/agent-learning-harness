GW.exercise({
  id: "gi-4-1-d",
  title: "Bug report: shared memory is the bottleneck",
  file: "conflict_bug.js",
  timebox: 20,
  prompt: `
<p><strong>The report.</strong> "<code>colSums</code> sums each column of 32-row strips of a matrix. The profiler says shared-memory bank conflicts are through the roof."</p>
<p>Each block loads a 32 × 32 tile (32 × 8 threads, four rows each) into shared memory, then each of 32 threads sums one tile column into <code>out[strip·cols + column]</code>. Remove the bank conflicts (zero at 128 × 128) without changing the output.</p>`,
  starter: `
function colSums(a, out, rows, cols) {
  const tile = shared("tile", 32 * 32);
  const c0 = blockIdx.x * 32, r0 = blockIdx.y * 32, tx = threadIdx.x;
  for (let j = 0; j < 32; j += 8) {
    const r = threadIdx.y + j;
    tile[r * 32 + tx] = (r0 + r < rows && c0 + tx < cols) ? a[(r0 + r) * cols + c0 + tx] : 0;
  }
  __syncthreads();
  if (threadIdx.y === 0) {
    let s = 0;
    for (let k = 0; k < 32; k++) s += tile[tx * 32 + k];   // thread tx sums ... which column?
    if (c0 + tx < cols) out[blockIdx.y * cols + c0 + tx] = s;
  }
}

function runColSums(a, out, rows, cols) {
  return gpu.launch(colSums, { grid: { x: Math.ceil(cols / 32), y: Math.ceil(rows / 32) }, block: { x: 32, y: 8 } }, a, out, rows, cols);
}

function main() {
  const rows = 64, cols = 64;
  const a = gpu.from(Array.from({ length: rows * cols }, (_, i) => i % 3));
  table(runColSums(a, gpu.alloc(2 * cols), rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runColSums");
    for (const [rows, cols] of [[32, 32], [40, 70], [128, 128]]) {
      const as = Array.from({ length: rows * cols }, (_, i) => (i * 5) % 9), strips = Math.ceil(rows / 32);
      const a = t.gpu.from(as), out = t.gpu.alloc(strips * cols);
      const s = run(a, out, rows, cols);
      let bad = -1;
      for (let b = 0; b < strips && bad < 0; b++) for (let c = 0; c < cols; c++) { let w = 0; for (let r = 32 * b; r < Math.min(rows, 32 * b + 32); r++) w += as[r * cols + c]; if (out.data[b * cols + c] !== w) { bad = b * cols + c; break; } }
      t.check(`${rows} × ${cols}: correct column sums`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      if (s && rows === 128) t.check("zero bank conflicts", s.bankConflicts === 0, `${s.bankConflicts} conflicts`);
    }
  },
  debrief: `
<p><strong>Two bugs, one line.</strong> <code>tile[tx·32 + k]</code> sums <em>row</em> tx, not column tx, so the output is wrong; and in each step k the 32 lanes read addresses tx·32 + k, all in bank k: a 32-way conflict. Reading <code>tile[k·32 + tx]</code> fixes both: column tx, and in each step the lanes read 32 consecutive words in 32 banks. When the access really must walk columns of a tile, pad the row to 33 or swizzle (2.1).</p>
<p><strong>The lesson.</strong> A profile shows symptoms ("bank conflicts"), and a fix aimed only at the symptom (padding) would have kept the wrong answer. Check correctness and intent first, then performance.</p>
<p><strong>Probes.</strong> Does shared memory help here at all? (Not much: each thread could sum its column directly from global memory with coalesced loads across the warp. Staging is useful when the data is reused.)</p>`,
});
