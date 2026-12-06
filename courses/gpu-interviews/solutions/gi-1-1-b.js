function epilogue(x, bias, res, out, rows, cols) {
  const T = gridDim.x * blockDim.x, n = rows * cols;
  for (let i = 4 * (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += 4 * T) {
    const xv = ldg4(x, i), bv = ldg4(bias, i % cols), rv = ldg4(res, i);
    stg4(out, i, [Math.max(0, xv[0] + bv[0]) + rv[0], Math.max(0, xv[1] + bv[1]) + rv[1], Math.max(0, xv[2] + bv[2]) + rv[2], Math.max(0, xv[3] + bv[3]) + rv[3]]);
  }
}
function runEpilogue(x, bias, res, out, rows, cols) {
  const n = rows * cols;
  return gpu.launch(epilogue, { grid: Math.max(1, Math.min(4 * gpu.spec.sms, Math.ceil(n / 1024))), block: 256 }, x, bias, res, out, rows, cols);
}
