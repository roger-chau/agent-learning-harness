function transposeKernel(inp, out, rows, cols) {
  const tile = shared("tile", 1024);
  const bx = blockIdx.x * 32, by = blockIdx.y * 32, tx = threadIdx.x;
  for (let j = 0; j < 32; j += 8) {
    const r = threadIdx.y + j;
    if (by + r < rows && bx + tx < cols) tile[r * 32 + (tx ^ r)] = inp[(by + r) * cols + bx + tx];
  }
  __syncthreads();
  for (let j = 0; j < 32; j += 8) {
    const c = threadIdx.y + j;
    if (bx + c < cols && by + tx < rows) out[(bx + c) * rows + by + tx] = tile[tx * 32 + (c ^ tx)];
  }
}
function runTranspose(inp, out, rows, cols) {
  return gpu.launch(transposeKernel, { grid: { x: Math.ceil(cols / 32), y: Math.ceil(rows / 32) }, block: { x: 32, y: 8 } }, inp, out, rows, cols);
}
