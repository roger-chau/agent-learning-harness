GW.exercise({
  id: "gi-2-1-a",
  title: "Transpose with a swizzle, not padding",
  file: "transpose.js",
  timebox: 30,
  prompt: `
<p><strong>The question.</strong> "Transpose a matrix through shared memory. Everyone pads the tile to 33 columns. Do it without padding."</p>
<p>Write a kernel and <code>runTranspose(inp, out, rows, cols)</code> (inp is rows × cols, row-major; out is cols × rows) returning the stats of one launch with 32 × 8 thread blocks, each block moving one 32 × 32 tile. Requirements:</p>
<ul>
<li>Correct for any rows and cols (not just multiples of 32).</li>
<li>Coalesced reads <em>and</em> writes: ≥ 95% of bytes moved are requested, on 256 × 256.</li>
<li>A shared tile of exactly 32 × 32 floats (4,096 bytes) and <strong>zero bank conflicts</strong>: index it with an XOR swizzle.</li>
</ul>`,
  starter: `
function transposeKernel(inp, out, rows, cols) {
  // TODO: const tile = shared("tile", 32 * 32);
}

function runTranspose(inp, out, rows, cols) {
  // TODO
}

function main() {
  const rows = 64, cols = 96;
  const inp = gpu.from(Array.from({ length: rows * cols }, (_, i) => i));
  const out = gpu.alloc(rows * cols);
  table(runTranspose(inp, out, rows, cols));
}
`,
  tests(t) {
    const run = t.fn("runTranspose");
    for (const [rows, cols] of [[1, 1], [5, 37], [64, 96], [256, 256]]) {
      const n = rows * cols, xs = Array.from({ length: n }, (_, i) => i * 3 + 1);
      const inp = t.gpu.from(xs), out = t.gpu.alloc(n);
      const s = run(inp, out, rows, cols);
      let bad = -1;
      for (let r = 0; r < rows && bad < 0; r++) for (let c = 0; c < cols; c++) if (out.data[c * rows + r] !== xs[r * cols + c]) { bad = c * rows + r; break; }
      t.check(`${rows} × ${cols}: correct`, bad < 0 && !!s, !s ? "return the stats" : `out[${bad}] = ${out.data[bad]}`);
      if (s && rows === 256) {
        t.check("coalesced reads and writes (≥ 95%)", s.bytesRequested / s.bytesMoved >= 0.95, `${(100 * s.bytesRequested / s.bytesMoved).toFixed(1)}%`);
        t.check("an unpadded 32 × 32 tile", s.sharedPerBlock === 4096, `${s.sharedPerBlock} bytes of shared memory per block`);
        t.check("zero bank conflicts", s.bankConflicts === 0 && s.sharedLoads > 0, `${s.bankConflicts} conflicts`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Store element (r, c) of the tile at <code>r·32 + (c ^ r)</code>. Writing a tile row (fixed r, lanes over c) hits banks c ^ r: all distinct. Reading a tile column for the transposed write (fixed c, lanes over r) hits banks c ^ r over r: also all distinct. Each thread handles 4 rows (r = threadIdx.y + 8j), with bounds checks on both the read and the write for ragged edges.</p>
<pre><code>const tile = shared("tile", 1024);
const bx = blockIdx.x * 32, by = blockIdx.y * 32, tx = threadIdx.x;
for (let j = 0; j &lt; 32; j += 8) {
  const r = threadIdx.y + j;
  if (by + r &lt; rows &amp;&amp; bx + tx &lt; cols) tile[r * 32 + (tx ^ r)] = inp[(by + r) * cols + bx + tx];
}
__syncthreads();
for (let j = 0; j &lt; 32; j += 8) {
  const c = threadIdx.y + j;          // a column of the input tile = a row of the output
  if (bx + c &lt; cols &amp;&amp; by + tx &lt; rows) out[(bx + c) * rows + by + tx] = tile[tx * 32 + (c ^ tx)];
}</code></pre>
<p><strong>Why swizzles matter beyond this drill.</strong> Padding wastes shared memory, and it breaks layouts that hardware expects: TMA writes and wgmma reads use XOR swizzles (32, 64 or 128 bytes), never padding. Explaining that connects a "classic" question to Hopper (<em>GPUs from First Principles</em> 13.1).</p>
<p><strong>Probes.</strong> Transpose in place? (Square tiles: swap tile (i, j) with (j, i), both through shared memory; the diagonal tile transposes itself.) FP16 elements? (Two per 32-bit bank word: swizzle at the granularity of 4-byte or 16-byte chunks.) Is it memory-bound? (Yes: 8 bytes per element, so judge it against a copy kernel.)</p>`,
});
