function partialSums(x, partial, n) {
  const part = shared("part", 32);
  let v = 0;
  for (let i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += x[i];
  for (let d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
  const lane = threadIdx.x % 32, w = threadIdx.x >> 5;
  if (lane === 0) part[w] = v;
  __syncthreads();
  if (w === 0) {
    v = lane < blockDim.x / 32 ? part[lane] : 0;
    for (let d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (lane === 0) partial[blockIdx.x] = v;
  }
}
function runDetSum(x, n, opts) {
  const G = 4 * gpu.spec.sms;
  const partial = gpu.alloc(G), out = gpu.alloc(1);
  const s1 = gpu.launch(partialSums, { grid: G, block: 256, ...opts }, x, partial, n);
  const s2 = gpu.launch(partialSums, { grid: 1, block: 256, ...opts }, partial, out, G);
  return { sum: out.data[0], stats: [s1, s2] };
}
