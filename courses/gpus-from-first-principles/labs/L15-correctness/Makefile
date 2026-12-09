LAB := L15
SRC := l15.cu
include ../common/lab.mk

# compute-sanitizer on the four kernels only (./L15 --bugs). One tool at a time:
#   make memcheck | racecheck | initcheck | synccheck
# make sanitize runs all four and stops at the first that reports anything. When all four are clean it
# writes sanitize.ok with this build's hash, which make run checks.
.PHONY: sanitize memcheck racecheck initcheck synccheck
memcheck racecheck initcheck synccheck: $(BIN)
	compute-sanitizer --tool $@ --error-exitcode 9 ./$(BIN) --bugs
sanitize: $(BIN)
	rm -f sanitize.ok
	compute-sanitizer --tool memcheck --error-exitcode 9 ./$(BIN) --bugs
	compute-sanitizer --tool racecheck --error-exitcode 9 ./$(BIN) --bugs
	compute-sanitizer --tool initcheck --error-exitcode 9 ./$(BIN) --bugs
	compute-sanitizer --tool synccheck --error-exitcode 9 ./$(BIN) --bugs
	./$(BIN) --hash > sanitize.ok
	@echo "All four tools are clean for this build. Now: make run"
