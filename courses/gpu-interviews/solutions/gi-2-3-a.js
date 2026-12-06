function gemmKernel(A, B, C, M, N, K) {
  const sA = shared("sA", 32 * 16), sB = shared("sB", 16 * 32);
  const t = threadIdx.x, w = t >> 5, lane = t & 31;
  const row0 = blockIdx.y * 32, col0 = blockIdx.x * 32, wr = (w >> 1) * 16, wc = (w & 1) * 16;
  let acc = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let k0 = 0; k0 < K; k0 += 16) {
    const i = 4 * t;
    stg4(sA, i, ldg4(A, (row0 + (i >> 4)) * K + k0 + (i & 15)));
    stg4(sB, i, ldg4(B, (k0 + (i >> 5)) * N + col0 + (i & 31)));
    __syncthreads();
    acc = __mma_sync(sA, wr * 16, 16, sB, wc, 32, acc);
    __syncthreads();
  }
  const r = row0 + wr + (lane >> 1), c = col0 + wc + (lane & 1) * 8;
  for (let j = 0; j < 8; j++) C[r * N + c + j] = acc[j];
}
function runGemm(A, B, C, M, N, K) {
  return gpu.launch(gemmKernel, { grid: { x: N / 32, y: M / 32 }, block: 128 }, A, B, C, M, N, K);
}
