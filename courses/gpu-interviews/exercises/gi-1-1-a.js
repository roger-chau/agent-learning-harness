GW.exercise({
  id: "gi-1-1-a",
  title: "SAXPY at the memory roof",
  file: "saxpy.js",
  timebox: 20,
  prompt: `
<p><strong>The question.</strong> "Write SAXPY, <code>y = a·x + y</code>, for any n, as fast as the memory system allows."</p>
<p>Write the kernel <code>saxpy(a, x, y, n)</code> and <code>runSaxpy(a, x, y, n)</code>, which launches it and returns the stats. Requirements, checked on the simulator:</p>
<ul>
<li>Correct for every n, including n that isn't a multiple of 4 (handle the tail).</li>
<li>A <strong>grid-stride loop</strong> with at most 4 blocks per SM (<code>gpu.spec.sms</code>), 256 threads per block.</li>
<li><strong>16-byte vector accesses</strong> (<code>ldg4</code>/<code>stg4</code>) for the body: at most 1.1 × 3n/128 warp-level memory instructions for large n.</li>
<li>At least 95% of the bytes moved are bytes requested.</li>
</ul>`,
  starter: `
function saxpy(a, x, y, n) {
  // TODO: grid-stride over groups of 4 elements, then the tail
}

function runSaxpy(a, x, y, n) {
  // TODO: launch and return the stats
}

function main() {
  const n = 10003;
  const x = gpu.from(Array.from({ length: n }, (_, i) => i % 7));
  const y = gpu.from(Array.from({ length: n }, () => 1));
  table(runSaxpy(2, x, y, n));
}
`,
  tests(t) {
    const run = t.fn("runSaxpy");
    const sms = t.gpu.spec.sms;
    for (const n of [1, 3, 4, 7, 1000, 4099, 65536]) {
      const xs = Array.from({ length: n }, (_, i) => (i * 13) % 17 - 8), ys = Array.from({ length: n }, (_, i) => (i % 5) - 2);
      const x = t.gpu.from(xs), y = t.gpu.from(ys);
      const s = run(3, x, y, n);
      let bad = -1;
      for (let i = 0; i < n; i++) if (y.data[i] !== 3 * xs[i] + ys[i]) { bad = i; break; }
      t.check(`n = ${n}: correct`, bad < 0 && !!s, !s ? "return the stats" : `y[${bad}] = ${y.data[bad]}, want ${3 * xs[bad] + ys[bad]}`);
      if (s && n === 65536) {
        t.check("grid-stride: at most 4 blocks per SM, 256 threads per block", s.blocks <= 4 * sms && s.threads <= 4 * sms * 256, `${s.blocks} blocks, ${s.threads} threads`);
        t.check("vectorised: ≤ 1.1 × 3n/128 memory instructions", s.memInstructions <= 1.1 * 3 * n / 128, `${s.memInstructions} (scalar code needs ${3 * n / 32})`);
        t.check("≥ 95% of bytes moved are requested", s.bytesRequested / s.bytesMoved >= 0.95, `${(100 * s.bytesRequested / s.bytesMoved).toFixed(1)}%`);
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Each thread starts at group <code>g = blockIdx.x·blockDim.x + threadIdx.x</code> of four elements and strides by the total thread count, loading and storing four floats per instruction. The last n mod 4 elements are done with scalar accesses by the first few threads. Launch about 2 to 4 blocks per SM: enough warps to keep many requests in flight, few enough that each thread does several iterations and launch overhead is amortised.</p>
<pre><code>function saxpy(a, x, y, n) {
  const T = gridDim.x * blockDim.x, n4 = n - n % 4;
  for (let i = 4 * (blockIdx.x * blockDim.x + threadIdx.x); i &lt; n4; i += 4 * T) {
    const xv = ldg4(x, i), yv = ldg4(y, i);
    stg4(y, i, [a * xv[0] + yv[0], a * xv[1] + yv[1], a * xv[2] + yv[2], a * xv[3] + yv[3]]);
  }
  const j = n4 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j &lt; n) y[j] = a * x[j] + y[j];
}</code></pre>
<p><strong>What interviewers probe.</strong> Why vectorise if the kernel is memory-bound anyway? (Fewer instructions and more bytes per request in flight, which matters when occupancy is limited; on real GPUs 128-bit loads are measurably faster at small grid sizes.) What does the alignment requirement mean for a pointer offset by one element? (Peel a prologue, or fall back to scalar.) What is the roofline time on an H100 for n = 2²⁸? (12 bytes per element, 3.2 GB in about 1 ms at 3.35 TB/s.) Would you use <code>int</code> for the index at n = 3·10⁹? (No: 64-bit, or the loop overflows.)</p>`,
});
