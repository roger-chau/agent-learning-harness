# Lab Y6: a CI build that reuses everything. The steps are on the lab page in Groundwork.
# gw.yml is the kas project (pin its commits); fresh.yml the overlay for the fresh build.
#
#   make serve    start the hash equivalence server and the sstate mirror (run where the bitbake checkout is on PATH)
#   make dump     write gw.json, the combined configuration as kas sees it
#   make check FRESH=<fresh build directory> [BUILDSTATS=<producer's tmp/buildstats/<date>>]
#   make submit   send results.json to your local Groundwork

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765
FRESH      ?=
BUILDSTATS ?=

.PHONY: serve dump check submit clean
serve:
	mkdir -p /srv/gw/sstate
	bitbake-hashserv --bind 127.0.0.1:8686 --database /srv/gw/hashserv.db &
	$(PY) -m http.server --bind 127.0.0.1 --directory /srv/gw/sstate 8687 &

dump:
	kas dump --format json gw.yml:fresh.yml > gw.json

check:
	@test -n "$(FRESH)" || { echo "usage: make check FRESH=<fresh build directory>"; exit 1; }
	$(PY) check.py --fresh $(FRESH) $(if $(BUILDSTATS),--buildstats $(BUILDSTATS))

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f results.json gw.json
