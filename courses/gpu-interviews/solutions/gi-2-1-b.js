function gatherKernel(table, ids, out, nIds, dim) {
  const i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (i >= nIds) return;
  const src = ids[i] * dim, dst = i * dim;
  for (let d = 4 * lane; d < dim; d += 128) stg4(out, dst + d, ldg4(table, src + d));
}
function runGather(table, ids, out, nIds, dim) {
  return gpu.launch(gatherKernel, { grid: Math.ceil(nIds / 8), block: Math.min(256, 32 * nIds) }, table, ids, out, nIds, dim);
}
