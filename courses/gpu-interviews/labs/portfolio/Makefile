# GPU Interviews portfolio: a Triton GEMM and a fused attention forward, measured on a rented GPU.
#
#   make run      correctness on every shape, then speed against cuBLAS and SDPA; writes results.json
#   make quick    small shapes only, no results.json (for development)
#   make submit   send results.json to your local Groundwork (copy it home first if you're on a rented box)
#   make ir       Triton's intermediate stages (TTIR, TTGIR, LLVM IR, PTX, cubin) into ir/
#   make sass     disassemble the cubins in ir/ (needs cuobjdump from the CUDA toolkit)
#   make regs     registers, shared memory and spills per kernel, from the cubins
#   make ncu      Nsight Compute on the main shapes only (autotuning runs are excluded via NVTX)
#   make nsys     Nsight Systems timeline

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765

.PHONY: run quick submit ir ptx sass regs ncu nsys clean
run:
	$(PY) bench.py

quick:
	$(PY) bench.py --quick

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

ir:
	rm -rf ir && TRITON_CACHE_DIR=$(CURDIR)/ir $(PY) bench.py --quick && \
	find ir \( -name '*.ttgir' -o -name '*.ptx' \) | sort

ptx: ir

sass: ir
	@for f in $$(find ir -name '*.cubin'); do cuobjdump -sass $$f > $${f%.cubin}.sass && echo "wrote $${f%.cubin}.sass"; done

regs: ir
	@for f in $$(find ir -name '*.cubin'); do echo "== $$f"; cuobjdump -res-usage $$f | grep -E 'Function|REG'; done

ncu:
	ncu --set full --nvtx --nvtx-include "profile/" -f -o portfolio $(PY) bench.py --profile

nsys:
	nsys profile -f true -o portfolio $(PY) bench.py --profile

clean:
	rm -rf ir results.json portfolio.ncu-rep portfolio.nsys-rep __pycache__
