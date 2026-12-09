# Lab Y3: an image on a budget. The steps are on the lab page in Groundwork.
# gw-small.wks is the starting .wks file; predicted.txt is where your prediction goes.
# Run these from a shell where the build environment is sourced.
#
#   make check    read the .wic's partition table and root filesystem, compare with predicted.txt,
#                 read the testimage results; writes results.json
#   make submit   send results.json to your local Groundwork

PY         ?= python3
IMAGE      ?= gw-image-small
GROUNDWORK ?= http://127.0.0.1:8765

.PHONY: check submit clean
check:
	$(PY) check.py --image $(IMAGE)

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json
