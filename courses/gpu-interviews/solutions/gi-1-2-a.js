function sumKernel(x, out, n) {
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
    if (lane === 0) atomicAdd(out, 0, v);
  }
}
function runSum(x, out, n) {
  return gpu.launch(sumKernel, { grid: Math.max(1, Math.min(4 * gpu.spec.sms, Math.ceil(n / 256))), block: 256 }, x, out, n);
}
