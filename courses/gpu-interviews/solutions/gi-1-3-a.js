function scanKernel(x, out, sums, n) {
  const tot = shared("tot", 8);
  const i = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  let v = i < n ? x[i] : 0;
  for (let d = 1; d < 32; d <<= 1) { const y = __shfl_up_sync(0xffffffff, v, d); if (lane >= d) v += y; }
  if (lane === 31) tot[w] = v;
  __syncthreads();
  if (w === 0) {
    let s = lane < 8 ? tot[lane] : 0;
    for (let d = 1; d < 32; d <<= 1) { const y = __shfl_up_sync(0xffffffff, s, d); if (lane >= d) s += y; }
    if (lane < 8) tot[lane] = s;
  }
  __syncthreads();
  if (w > 0) v += tot[w - 1];
  if (i < n) out[i] = v;
  if (threadIdx.x === 255) sums[blockIdx.x] = v;
}
function runBlockScan(x, out, sums, n) {
  return gpu.launch(scanKernel, { grid: Math.ceil(n / 256), block: 256 }, x, out, sums, n);
}
