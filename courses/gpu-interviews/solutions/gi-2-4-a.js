function topkKernel(x, idx, rows, cols, k) {
  const r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const vs = [], is = [];
  for (let c = lane; c < cols; c += 32) {
    const v = x[r * cols + c];
    let p = vs.length;
    while (p > 0 && (vs[p - 1] < v)) p--;
    if (p < k) { vs.splice(p, 0, v); is.splice(p, 0, c); if (vs.length > k) { vs.pop(); is.pop(); } }
  }
  let h = 0;
  for (let j = 0; j < k; j++) {
    let bv = h < vs.length ? vs[h] : -Infinity, bi = h < vs.length ? is[h] : cols;
    for (let d = 16; d > 0; d >>= 1) {
      const ov = __shfl_xor_sync(0xffffffff, bv, d), oi = __shfl_xor_sync(0xffffffff, bi, d);
      if (ov > bv || (ov === bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (h < is.length && is[h] === bi) h++;
    if (lane === 0) idx[r * k + j] = bi;
  }
}
function runTopK(x, idx, rows, cols, k) {
  return gpu.launch(topkKernel, { grid: Math.ceil(rows / 8), block: Math.min(256, 32 * rows) }, x, idx, rows, cols, k);
}
