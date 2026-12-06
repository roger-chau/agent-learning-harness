function attnKernel(Q, K, V, O, nq, nk) {
  const sK = shared("sK", 32 * 16), sV = shared("sV", 32 * 16);
  const t = threadIdx.x, w = t >> 5, lane = t & 31, q = blockIdx.x * 16 + w;
  const mine = lane < 16 ? Q[q * 16 + lane] : 0;
  const qv = []; for (let c = 0; c < 16; c++) qv.push(__shfl_sync(0xffffffff, mine, c));
  let m = -Infinity, l = 0, o = 0;
  for (let k0 = 0; k0 < nk; k0 += 32) {
    sK[t] = K[k0 * 16 + t]; sV[t] = V[k0 * 16 + t];
    __syncthreads();
    let s = 0; for (let c = 0; c < 16; c++) s += qv[c] * sK[lane * 16 + c];
    s /= 4;
    let tm = s;
    for (let d = 16; d > 0; d >>= 1) tm = Math.max(tm, __shfl_xor_sync(0xffffffff, tm, d));
    const mn = Math.max(m, tm), alpha = Math.exp(m - mn), p = Math.exp(s - mn);
    let ps = p;
    for (let d = 16; d > 0; d >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, d);
    let acc = 0;
    for (let j = 0; j < 32; j++) { const pj = __shfl_sync(0xffffffff, p, j); if (lane < 16) acc += pj * sV[j * 16 + lane]; }
    o = o * alpha + acc; l = l * alpha + ps; m = mn;
    __syncthreads();
  }
  if (lane < 16) O[q * 16 + lane] = o / l;
}
function runAttention(Q, K, V, O, nq, nk) {
  return gpu.launch(attnKernel, { grid: nq / 16, block: 512 }, Q, K, V, O, nq, nk);
}
