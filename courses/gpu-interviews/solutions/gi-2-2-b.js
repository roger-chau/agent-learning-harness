function layerNormKernel(x, gamma, beta, y, rows, cols, eps) {
  const r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const v = [];
  let s = 0;
  for (let c = lane; c < cols; c += 32) { const a = x[r * cols + c]; v.push(a); s += a; }
  for (let d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
  const mu = s / cols;
  let q = 0;
  for (let k = 0; k < v.length; k++) q += (v[k] - mu) * (v[k] - mu);
  for (let d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffff, q, d);
  const rstd = 1 / Math.sqrt(q / cols + eps);
  for (let k = 0, c = lane; c < cols; c += 32, k++) y[r * cols + c] = (v[k] - mu) * rstd * gamma[c] + beta[c];
}
function runLayerNorm(x, gamma, beta, y, rows, cols, eps) {
  return gpu.launch(layerNormKernel, { grid: Math.ceil(rows / 8), block: Math.min(256, 32 * rows) }, x, gamma, beta, y, rows, cols, eps);
}
