GW.exercise({
  id: "gi-2-3-a",
  title: "A tensor-core GEMM that loads each tile once",
  file: "gemm_mma.js",
  timebox: 40,
  prompt: `
<p><strong>The question.</strong> "Write a GEMM on tensor cores. Then tell me how many times each element of A is read from global memory."</p>
<p>C = A·B with A M × K, B K × N, all row-major; M and N are multiples of 32, K a multiple of 16. <code>__mma_sync(sA, aOff, lda, sB, bOff, ldb, acc)</code> multiplies a 16 × 16 tile of A by a 16 × 16 tile of B (FP16 inputs, FP32 accumulate) and returns the warp's updated accumulator: lane l holds row l ≫ 1, columns 8·(l &amp; 1) … +7 of the 16 × 16 result. Write a kernel and <code>runGemm(A, B, C, M, N, K)</code> returning the stats of one launch. Requirements:</p>
<ul>
<li>Correct within FP16 input rounding.</li>
<li>Exactly M·N·K / 4,096 MMA operations.</li>
<li>Each block computes a 32 × 32 tile of C with 4 warps, staging A and B tiles in shared memory, so that global loads total at most 1.1 × (each A element N/32 times + each B element M/32 times) plus the C writes, in bytes.</li>
</ul>`,
  starter: `
function gemmKernel(A, B, C, M, N, K) {
  // TODO: shared tiles, a k loop, __mma_sync per warp, then write the accumulator
}

function runGemm(A, B, C, M, N, K) {
  // TODO
}

function main() {
  const M = 64, N = 64, K = 32;
  const A = gpu.from(Array.from({ length: M * K }, (_, i) => Math.sin(i)));
  const B = gpu.from(Array.from({ length: K * N }, (_, i) => Math.cos(i)));
  const C = gpu.alloc(M * N);
  table(runGemm(A, B, C, M, N, K));
}
`,
  tests(t) {
    const run = t.fn("runGemm");
    for (const [M, N, K] of [[32, 32, 16], [64, 96, 48], [128, 128, 64]]) {
      const As = Array.from({ length: M * K }, (_, i) => Math.sin(i * 1.3)), Bs = Array.from({ length: K * N }, (_, i) => Math.cos(i * 0.7) * 0.9);
      const A = t.gpu.from(As), B = t.gpu.from(Bs), C = t.gpu.alloc(M * N);
      const s = run(A, B, C, M, N, K);
      let e = 0;
      for (let r = 0; r < M; r++) for (let c = 0; c < N; c++) { let w = 0; for (let k = 0; k < K; k++) w += A.data[r * K + k] * B.data[k * N + c]; e = Math.max(e, Math.abs(C.data[r * N + c] - w)); }
      const budget = K * 2 * 2 ** -11 + 1e-6;
      t.check(`${M} × ${N} × ${K}: correct within FP16 rounding`, !!s && e <= budget, !s ? "return the stats" : `max error ${e.toExponential(2)}, budget ${budget.toExponential(2)}`);
      if (s) {
        t.check(`${M} × ${N} × ${K}: ${M * N * K / 4096} MMA operations`, s.tensorOps === M * N * K / 4096, `${s.tensorOps}`);
        if (M === 128) {
          const limit = 1.1 * 4 * (M * K * (N / 32) + K * N * (M / 32)) + 4 * M * N;
          t.check("each tile loaded once per block (global bytes)", s.bytesRequested <= limit, `${s.bytesRequested} bytes requested, limit ${Math.round(limit)}`);
        }
      }
    }
  },
  debrief: `
<p><strong>Model answer.</strong> Block (bx, by) owns C[32·by … +31, 32·bx … +31]; warp w owns the 16 × 16 quarter at ((w ≫ 1)·16, (w &amp; 1)·16). For each k step of 16, the 128 threads load the 32 × 16 A tile and the 16 × 32 B tile into shared memory with one 16-byte access each, barrier, each warp calls <code>__mma_sync</code> on its A row-slice and B column-slice, barrier. After the loop, lane l writes its 8 accumulator values to row l ≫ 1, columns 8·(l &amp; 1) … +7 of its quarter.</p>
<p><strong>The counting question.</strong> Each element of A is loaded once per block column: N/32 times. Each element of B is loaded M/32 times. With 32 × 32 tiles that's 2·M·N·K·4 / 32 bytes for 2·M·N·K FLOPs: an intensity of 8 FLOPs per byte, far below what tensor cores need (an H100 needs about 300 FLOPs per DRAM byte). The ladder from here: bigger block tiles (128 × 128 gives 32 per byte of L2 traffic per block, multiplied by reuse in L2), multiple k stages in flight (cp.async or TMA), warp tiles of several MMAs to reuse fragments in registers, and a swizzled shared layout to avoid the conflicts these tiles cause (<em>GPUs from First Principles</em> Part 4 and 13).</p>
<p><strong>Probes.</strong> What limits a 128 × 128 tile? (Registers: 128·128 FP32 accumulators over 256 threads is 64 per thread, plus fragments.) Why must K be a multiple of 16? (The MMA shape; pad, or mask the last step with zeros.) What does the epilogue cost? (C written once: M·N·4 bytes, negligible next to the K loop unless K is small.)</p>`,
});
