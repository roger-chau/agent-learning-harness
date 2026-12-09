# Lab Y1: first build, and what rebuilds. The steps are on the lab page in Groundwork.
# Run these from a shell where the build environment is sourced.
#
#   make check    compare predictions.txt with the tasks your latest build ran; writes results.json
#   make tasks    print the tasks your latest build ran (look only after you have predicted)
#   make submit   send results.json to your local Groundwork

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765

.PHONY: check tasks submit clean
check:
	$(PY) check.py

tasks:
	$(PY) check.py --show

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json
