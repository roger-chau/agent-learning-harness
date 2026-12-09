function histKernel(data, bins, n) {
  const h = shared("h", 256, "i32");
  h[threadIdx.x] = 0;
  __syncthreads();
  for (let i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(h, data[i], 1);
  __syncthreads();
  const c = h[threadIdx.x];
  if (c) atomicAdd(bins, threadIdx.x, c);
}
function runHistogram(data, bins, n) {
  return gpu.launch(histKernel, { grid: Math.max(1, Math.min(4 * gpu.spec.sms, Math.ceil(n / 1024))), block: 256 }, data, bins, n);
}
