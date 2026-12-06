function saxpy(a, x, y, n) {
  const T = gridDim.x * blockDim.x, n4 = n - n % 4;
  for (let i = 4 * (blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += 4 * T) {
    const xv = ldg4(x, i), yv = ldg4(y, i);
    stg4(y, i, [a * xv[0] + yv[0], a * xv[1] + yv[1], a * xv[2] + yv[2], a * xv[3] + yv[3]]);
  }
  const j = n4 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) y[j] = a * x[j] + y[j];
}
function runSaxpy(a, x, y, n) {
  const blocks = Math.max(1, Math.min(4 * gpu.spec.sms, Math.ceil(n / 1024)));
  return gpu.launch(saxpy, { grid: blocks, block: 256 }, a, x, y, n);
}
