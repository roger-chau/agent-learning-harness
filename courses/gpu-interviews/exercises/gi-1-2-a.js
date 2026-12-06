GW.exercise({
  id: "gi-1-2-a",
  title: "Sum an array in one launch",
  file: "sum.js",
  timebox: 25,
  prompt: `
<p><strong>The question.</strong> "Sum 10 million floats. One kernel launch. Walk me through every level of the reduction."</p>
<p>Write a kernel and <code>runSum(x, out, n)</code>, which zeroes nothing (out starts at 0), launches once, leaves the total in <code>out[0]</code> and returns the stats. Requirements:</p>
<ul>
<li>Correct for every n tested.</li>
<li>At most 4 blocks per SM, with a grid-stride loop accumulating in registers.</li>
<li>Each warp reduces with <strong>shuffles</strong>, warps combine through shared memory with no bank conflicts, and each block issues <strong>exactly one</strong> global atomic.</li>
</ul>`,
  starter: `
function sumKernel(x, out, n) {
  // TODO
}

function runSum(x, out, n) {
  // TODO
}

function main() {
  const n = 100000;
  const x = gpu.from(Array.from({ length: n }, (_, i) => i % 3));
  const out = gpu.alloc(1);
  table(runSum(x, out, n));
  print(out.data[0]);
}
`,
  tests(t) {
    const run = t.fn("runSum"), sms = t.gpu.spec.sms;
    for (const n of [1, 31, 33, 1000, 65537]) {
      const xs = Array.from({ length: n }, (_, i) => ((i * 7) % 9) - 4);
      const want = xs.reduce((a, b) => a + b, 0);
      const x = t.gpu.from(xs), out = t.gpu.alloc(1);
      const s = run(x, out, n);
      t.check(`n = ${n}: sum ${want}`, !!s && out.data[0] === want, !s ? "return the stats" : `got ${out.data[0]}`);
      if (s && n === 65537) {
        t.check("at most 4 blocks per SM", s.blocks <= 4 * sms, `${s.blocks} blocks`);
        t.check("one global atomic per block", s.globalAtomics === s.blocks, `${s.globalAtomics} atomics for ${s.blocks} blocks`);
        t.check("warp shuffles do the in-warp tree", s.warpOps >= 5 * s.warps, `${s.warpOps} warp operations for ${s.warps} warps`);
        t.check("no bank conflicts", s.bankConflicts === 0, `${s.bankConflicts}`);
      }
    }
  },
  debrief: `
<p><strong>Model answer: four levels.</strong> (1) Each thread sums a grid-stride slice in a register, so most of the work is plain loads and adds. (2) Each warp folds its 32 partials with five <code>__shfl_down_sync</code> steps (16, 8, 4, 2, 1). (3) Lane 0 of each warp writes its sum to <code>shared</code>; after a barrier, warp 0 loads those values and shuffles again. (4) Thread 0 does one <code>atomicAdd</code> to the global total.</p>
<pre><code>function sumKernel(x, out, n) {
  const part = shared("part", 32);
  let v = 0;
  for (let i = blockIdx.x * blockDim.x + threadIdx.x; i &lt; n; i += gridDim.x * blockDim.x) v += x[i];
  for (let d = 16; d &gt; 0; d &gt;&gt;= 1) v += __shfl_down_sync(0xffffffff, v, d);
  const lane = threadIdx.x % 32, w = threadIdx.x &gt;&gt; 5;
  if (lane === 0) part[w] = v;
  __syncthreads();
  if (w === 0) {
    v = lane &lt; blockDim.x / 32 ? part[lane] : 0;
    for (let d = 16; d &gt; 0; d &gt;&gt;= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (lane === 0) atomicAdd(out, 0, v);
  }
}</code></pre>
<p><strong>Probes.</strong> Why not one atomic per thread? (Contention serialises them: millions of atomics on one address.) Is the result deterministic? (Not in floating point: the atomics' order varies, so the sum can differ in the last bits from run to run. See drill c.) What is the time on an H100 for 10⁷ floats? (40 MB at about 3 TB/s is 13 µs, so launch overhead matters; this is why a single launch was asked for.) What changes for FP16 input? (Accumulate in FP32.)</p>`,
});
