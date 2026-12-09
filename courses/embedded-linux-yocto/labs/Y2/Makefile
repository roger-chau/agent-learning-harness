# Lab Y2: your own layer. The steps are on the lab page in Groundwork.
# src/ has the program, patches/ the product layer's patch, oeqa/ the runtime test to complete.
# Run these from a shell where the build environment is sourced.
#
#   make check    check layers, version choice, patch, image and tests; writes results.json
#   make submit   send results.json to your local Groundwork

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765

.PHONY: check submit clean
check:
	$(PY) check.py

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json
