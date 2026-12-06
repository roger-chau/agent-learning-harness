function colSums(a, out, rows, cols) {
  const tile = shared("tile", 32 * 32);
  const c0 = blockIdx.x * 32, r0 = blockIdx.y * 32, tx = threadIdx.x;
  for (let j = 0; j < 32; j += 8) {
    const r = threadIdx.y + j;
    tile[r * 32 + tx] = (r0 + r < rows && c0 + tx < cols) ? a[(r0 + r) * cols + c0 + tx] : 0;
  }
  __syncthreads();
  if (threadIdx.y === 0) {
    let s = 0;
    for (let k = 0; k < 32; k++) s += tile[k * 32 + tx];
    if (c0 + tx < cols) out[blockIdx.y * cols + c0 + tx] = s;
  }
}
function runColSums(a, out, rows, cols) {
  return gpu.launch(colSums, { grid: { x: Math.ceil(cols / 32), y: Math.ceil(rows / 32) }, block: { x: 32, y: 8 } }, a, out, rows, cols);
}
