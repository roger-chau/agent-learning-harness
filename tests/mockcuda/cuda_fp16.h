#pragma once
#include "cuda_runtime.h"
struct __half { unsigned short x; };
struct __half2 { __half x, y; };
typedef __half half;
typedef __half2 half2;
__half __hadd(__half, __half);
__half __hmul(__half, __half);
__half2 __hfma2(__half2, __half2, __half2);
__half2 __halves2half2(__half, __half);
__half __low2half(__half2);
__half __high2half(__half2);
float __low2float(__half2);
float __high2float(__half2);
__half2 __float2half2_rn(float);
__half __float2half(float);
__half __float2half_rn(float);
float __half2float(__half);
__half2 __floats2half2_rn(float, float);
float2 __half22float2(__half2);
__half2 __hadd2(__half2, __half2);
__half2 __hsub2(__half2, __half2);
__half2 __hmul2(__half2, __half2);
__half2 __half2half2(__half);
__half2 __float22half2_rn(float2);
__half __hsub(__half, __half);
__half __hfma(__half, __half, __half);
__half __ushort_as_half(unsigned short);
unsigned short __half_as_ushort(__half);
