# Lab Y7: the product build. The steps are on the lab page in Groundwork.
# gw.conf is the starting distro and gw-product-image.bb the starting image (both go into meta-groundwork);
# recipes.txt lists the recipes whose packages must come out identical from build B.
#
#   make rebuild-b   in build B's shell: force each recipe in recipes.txt to compile again, then build them
#   make check B=~/yocto/build-reproducible-b/tmp/deploy/rpm
#                    in build A's shell: distro, image, size, licences, SBOM, reproducibility, tests and a timed
#                    QEMU boot to the login prompt; writes results.json (and boot.log)
#   make submit      send results.json to your local Groundwork

PY         ?= python3
IMAGE      ?= gw-product-image
GROUNDWORK ?= http://127.0.0.1:8765
B          ?=
RECIPES    := $(shell sed -e 's/\#.*//' recipes.txt)

.PHONY: rebuild-b check submit clean
rebuild-b:
	@test -n "$$BUILDDIR" || { echo "source build B's environment first"; exit 1; }
	for r in $(RECIPES); do bitbake -f -c compile $$r || exit 1; done
	bitbake $(RECIPES)

check:
	$(PY) check.py --image $(IMAGE) --b "$(B)"

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json boot.log
