function argmaxKernel(x, idx, rows, cols) {
  const r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (r >= rows) return;
  let bv = -Infinity, bi = cols;
  for (let c = lane; c < cols; c += 32) { const v = x[r * cols + c]; if (v > bv) { bv = v; bi = c; } }
  for (let d = 16; d > 0; d >>= 1) {
    const ov = __shfl_xor_sync(0xffffffff, bv, d), oi = __shfl_xor_sync(0xffffffff, bi, d);
    if (ov > bv || (ov === bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane === 0) idx[r] = bi;
}
function runArgmax(x, idx, rows, cols) {
  return gpu.launch(argmaxKernel, { grid: Math.ceil(rows / 8), block: Math.min(256, 32 * rows) }, x, idx, rows, cols);
}
