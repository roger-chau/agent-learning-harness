# Distributed GPU Systems, lab DL2. Run on a machine with 2–8 NVIDIA GPUs and PyTorch with CUDA.
#
#   make run      torchrun on every visible GPU (or NGPU=4); writes results.json on rank 0
#   make quick    a short run to check the setup, no results.json
#   make submit   send results.json to your local Groundwork (copy it home first from a rented box)
#   make nsys     a short run under Nsight Systems, one timeline per rank

PY         ?= python3
NGPU       ?= $(shell $(PY) -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
GROUNDWORK ?= http://127.0.0.1:8765
SCRIPT     := lab.py
ARGS       ?=

.PHONY: run quick submit nsys clean
run:
	torchrun --standalone --nproc_per_node=$(NGPU) $(SCRIPT) $(ARGS)

quick:
	torchrun --standalone --nproc_per_node=$(NGPU) $(SCRIPT) --quick $(ARGS)

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

nsys:
	torchrun --standalone --nproc_per_node=$(NGPU) --no-python nsys profile -f true -o DL2_%q{RANK} --trace=cuda,nvtx,osrt $(PY) $(SCRIPT) --quick $(ARGS)

clean:
	rm -f results.json *.nsys-rep
