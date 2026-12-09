#pragma once
#include "../cuda_runtime.h"
namespace cub {
struct DeviceReduce { template <class In, class Out> static cudaError_t Sum(void*, size_t&, In, Out, int, cudaStream_t = 0); };
struct DeviceScan { template <class In, class Out, class N> static cudaError_t ExclusiveSum(void*, size_t&, In, Out, N, cudaStream_t = 0); };
}
