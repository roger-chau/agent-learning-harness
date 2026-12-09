function blur3(x, y, n) {
  const s = shared("s", 258);
  const i = blockIdx.x * blockDim.x + threadIdx.x, t = threadIdx.x + 1;
  s[t] = x[Math.min(i, n - 1)];
  if (threadIdx.x === 0) s[0] = x[Math.max(i - 1, 0)];
  if (threadIdx.x === blockDim.x - 1) s[t + 1] = x[Math.min(i + 1, n - 1)];
  __syncthreads();
  if (i < n) y[i] = (s[t - 1] + s[t] + s[t + 1]) / 3;
}
function runBlur(x, y, n) {
  return gpu.launch(blur3, { grid: Math.ceil(n / 256), block: 256 }, x, y, n);
}
