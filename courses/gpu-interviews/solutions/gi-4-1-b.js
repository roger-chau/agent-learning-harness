function normalize(x, y, n) {
  const s = shared("s", 256);
  const i = blockIdx.x * 256 + threadIdx.x;
  s[threadIdx.x] = i < n ? Math.abs(x[i]) : 0;
  __syncthreads();
  for (let d = 128; d > 0; d >>= 1) {
    if (threadIdx.x < d) s[threadIdx.x] = Math.max(s[threadIdx.x], s[threadIdx.x + d]);
    __syncthreads();
  }
  if (i < n) y[i] = s[0] ? x[i] / s[0] : 0;
}
function runNormalize(x, y, n) {
  return gpu.launch(normalize, { grid: Math.ceil(n / 256), block: 256 }, x, y, n);
}
