function scaleRows(a, f, out, rows, cols) {
  const c = blockIdx.x * blockDim.x + threadIdx.x;
  const r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < rows && c < cols) out[r * cols + c] = a[r * cols + c] * f[r];
}
function runScaleRows(a, f, out, rows, cols) {
  return gpu.launch(scaleRows, { grid: { x: Math.ceil(cols / 32), y: Math.ceil(rows / 8) }, block: { x: 32, y: 8 } }, a, f, out, rows, cols);
}
