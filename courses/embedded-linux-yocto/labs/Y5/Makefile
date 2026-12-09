# Lab Y5: ship it legally. The steps are on the lab page in Groundwork.
# recipes.txt lists the recipes rebuilt in build B for the reproducibility comparison.
#
#   make rebuild-b   in build B's shell: force each recipe in recipes.txt to compile again, then build them
#   make check B=~/yocto/build-reproducible-b/tmp/deploy/rpm
#                    in build A's shell: policy, manifest, SBOM, CVE report, reproducibility; writes results.json
#   make submit      send results.json to your local Groundwork

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765
B          ?=
RECIPES    := $(shell sed -e 's/\#.*//' recipes.txt)

.PHONY: rebuild-b check submit clean
rebuild-b:
	@test -n "$$BUILDDIR" || { echo "source build B's environment first"; exit 1; }
	for r in $(RECIPES); do bitbake -f -c compile $$r || exit 1; done
	bitbake $(RECIPES)

check:
	@test -n "$(B)" || { echo "usage: make check B=<build B>/tmp/deploy/rpm"; exit 1; }
	$(PY) check.py --b $(B)

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json
