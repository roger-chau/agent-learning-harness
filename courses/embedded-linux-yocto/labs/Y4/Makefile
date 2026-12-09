# Lab Y4: build outside, run inside. The steps are on the lab page in Groundwork.
# src/ is the application (C, CMake, zlib); oeqa/ the runtime test to install in your layer.
#
#   make sdk-build   build src/ with the SDK, outside BitBake, into build/
#                    (run it in a shell where the SDK's environment-setup script is sourced, not the build environment)
#   make dist        package src/ as build/gwcalc-1.0.tar.gz, for devtool add
#   make check       check the SDK build, the recipe, the image and the tests; writes results.json
#                    (run it in a shell where the build environment is sourced)
#   make submit      send results.json to your local Groundwork

PY         ?= python3
GROUNDWORK ?= http://127.0.0.1:8765
SDK        ?= $(HOME)/gw-sdk

.PHONY: sdk-build dist check submit clean
sdk-build:
	@test -n "$$OECORE_TARGET_SYSROOT" || { echo "source $(SDK)/environment-setup-* first"; exit 1; }
	cmake -S src -B build
	cmake --build build

dist:
	mkdir -p build
	tar -czf build/gwcalc-1.0.tar.gz --transform 's,^src,gwcalc-1.0,' src

check:
	$(PY) check.py --sdk $(SDK)

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -rf build results.json
