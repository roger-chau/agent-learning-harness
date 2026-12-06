function countKernel(x, counts, n) {
  const i = blockIdx.x * blockDim.x + threadIdx.x;
  const m = __ballot_sync(0xffffffff, i < n && x[i] > 0);
  if ((threadIdx.x & 31) === 0) counts[i >> 5] = __popc(m);
}
function scatterKernel(x, base, out, n) {
  const i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  const keep = i < n && x[i] > 0;
  const m = __ballot_sync(0xffffffff, keep);
  if (keep) out[base[i >> 5] + __popc(m & ((1 << lane) - 1))] = x[i];
}
function runCompact(x, out, n, opts) {
  const blocks = Math.ceil(n / 256), warps = blocks * 8;
  const counts = gpu.alloc(warps, "i32"), base = gpu.alloc(warps, "i32");
  const s1 = gpu.launch(countKernel, { grid: blocks, block: 256, ...opts }, x, counts, n);
  let acc = 0;
  for (let w = 0; w < warps; w++) { base.data[w] = acc; acc += counts.data[w]; }
  const s2 = gpu.launch(scatterKernel, { grid: blocks, block: 256, ...opts }, x, base, out, n);
  return { count: acc, stats: [s1, s2] };
}
