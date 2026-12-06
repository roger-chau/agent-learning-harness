function softmaxKernel(x, y, rows, cols) {
  const r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const v = [];
  let m = -Infinity;
  for (let c = lane; c < cols; c += 32) { const a = x[r * cols + c]; v.push(a); m = Math.max(m, a); }
  for (let d = 16; d > 0; d >>= 1) m = Math.max(m, __shfl_xor_sync(0xffffffff, m, d));
  let z = 0;
  for (let k = 0; k < v.length; k++) { v[k] = Math.exp(v[k] - m); z += v[k]; }
  for (let d = 16; d > 0; d >>= 1) z += __shfl_xor_sync(0xffffffff, z, d);
  for (let k = 0, c = lane; c < cols; c += 32, k++) y[r * cols + c] = v[k] / z;
}
function runSoftmax(x, y, rows, cols) {
  return gpu.launch(softmaxKernel, { grid: Math.ceil(rows / 8), block: Math.min(256, 32 * rows) }, x, y, rows, cols);
}
