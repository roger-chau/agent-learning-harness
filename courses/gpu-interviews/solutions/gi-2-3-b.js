function gemvKernel(A, x, y, rows, cols) {
  const r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (r >= rows) return;
  let s = 0;
  for (let c = 4 * lane; c < cols; c += 128) {
    const a = ldg4(A, r * cols + c), v = ldg4(x, c);
    s += a[0] * v[0] + a[1] * v[1] + a[2] * v[2] + a[3] * v[3];
  }
  for (let d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
  if (lane === 0) y[r] = s;
}
function runGemv(A, x, y, rows, cols) {
  return gpu.launch(gemvKernel, { grid: Math.ceil(rows / 8), block: Math.min(256, 32 * rows) }, A, x, y, rows, cols);
}
