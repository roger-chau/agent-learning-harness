GW.exercise({
  id: "gi-2-3-b",
  title: "GEMV: why decode is memory-bound",
  file: "gemv.js",
  timebox: 20,
  prompt: `
<p><strong>The question.</strong> "Token generation multiplies every weight matrix by a single vector. Write that kernel, and tell me the tokens per second for a 70B model on one GPU."</p>
<p>y = A·x with A rows × cols row-major (cols a multiple of 4). Write a kernel and <code>runGemv(A, x, y, rows, cols)</code> returning the stats of one launch. Requirements:</p>
<ul>
<li>Correct.</li>
<li>One warp per row, 16-byte loads of A, a shuffle reduction: at most 1.1 × 2·rows·cols/128 + rows warp-level memory instructions.</li>
<li>DRAM traffic within 10% of the minimum: A once, x once (it's reused from L2), y once.</li>
</ul>`,
  starter: `
function gemvKernel(A, x, y, rows, cols) {
  // TODO
}

function runGemv(A, x, y, rows, cols) {
  // TODO
}

function main() {
  const rows = 64, cols = 512;
  const A = gpu.from(Array.from({ length: rows * cols }, (_, i) => (i % 7) - 3));
  const x = gpu.from(Array.from({ length: cols }, (_, i) => i % 3));
  const y = gpu.alloc(rows);
  table(runGemv(A, x, y, rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runGemv");
    for (const [rows, cols] of [[1, 4], [10, 36], [128, 1024]]) {
      const As = Array.from({ length: rows * cols }, (_, i) => ((i * 5) % 11) - 5), xs = Array.from({ length: cols }, (_, i) => (i % 4) - 1);
      const A = t.gpu.from(As), x = t.gpu.from(xs), y = t.gpu.alloc(rows);
      const s = run(A, x, y, rows, cols);
      let bad = -1;
      for (let r = 0; r < rows; r++) { let w = 0; for (let c = 0; c < cols; c++) w += As[r * cols + c] * xs[c]; if (y.data[r] !== w) { bad = r; break; } }
      t.check(`${rows} × ${cols}: correct`, bad < 0 && !!s, !s ? "return the stats" : `y[${bad}] = ${y.data[bad]}`);
      if (s && rows === 128) {
        t.check("one warp per row, vectorised", s.warps === rows && s.memInstructions <= 1.1 * 2 * rows * cols / 128 + rows, `${s.warps} warps, ${s.memInstructions} memory instructions`);
        const ideal = 4 * (rows * cols + cols + rows);
        t.check("DRAM bytes within 10% of the minimum", s.dramBytes <= 1.1 * ideal, `${s.dramBytes} bytes, minimum ${ideal}`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Warp r strides its lanes over row r with <code>ldg4</code> on A and on x (x is tiny and stays in L2, so every warp after the first hits cache), multiplies and accumulates, reduces with five shuffles, and lane 0 writes y[r]. The arithmetic intensity is 2 FLOPs per 4-byte weight, 0.5 FLOP per byte: hopelessly memory-bound on any GPU, so the time is the weight bytes over bandwidth.</p>
<p><strong>The number.</strong> A 70B model in FP16 is 140 GB of weights; every token reads all of them. At 3.35 TB/s that's about 42 ms per token, 24 tokens per second at batch 1, and two H100s are needed just to hold it. Batching B requests turns GEMV into a skinny GEMM that reads the weights once for B tokens, which is why serving systems batch; INT8 or INT4 weights cut the bytes by 2 or 4 (<em>GPUs from First Principles</em> 14.2).</p>
<p><strong>Probes.</strong> When does batching stop helping? (When B·2 FLOPs per weight byte reaches the GPU's ratio: around a batch of 150 to 300 in FP16 on an H100, before the KV cache takes over.) Column-major A? (Then lanes read along a column: give each thread a column, or each warp a column block, and reduce across warps.)</p>`,
});
