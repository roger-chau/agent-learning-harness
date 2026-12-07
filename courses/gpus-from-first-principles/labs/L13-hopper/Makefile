LAB := L13
SRC := l13.cu
ARCH ?= sm_90
LIBS := -lcuda -lcublas
include ../common/lab.mk

# Nsight Compute on the cuBLAS GEMM only (its kernel names contain "gemm"): read its SASS for HGMMA
# (warpgroup MMA) and UTMALDG (TMA loads), and its launch for the cluster shape.
.PHONY: ncu-gemm
ncu-gemm: $(BIN)
	ncu --set full -k regex:gemm -c 1 -o $(LAB)-gemm -f ./$(BIN)
	@echo "open $(LAB)-gemm.ncu-rep in Nsight Compute"
