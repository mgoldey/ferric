# Run every example input and report which ones pass.
#
#   make -C examples            all TOML inputs, then a summary
#   make -C examples python     the scripts in python/ (needs `import ferric`)
#   make -C examples list       what would run
#   make -C examples -B         run everything again
#
# Finished examples are skipped on the next run; a failed, timed-out or edited one runs again.
# Logs go to target/examples/. The exit status is nonzero if any example did not pass.
#
#   ONLY=water-r%     only names matching this make pattern (% is the wildcard), e.g. ONLY=full/%
#   SKIP=             names to leave out; the default is the one that needs a --features cuest build
#   TIMEOUT=600       seconds allowed per example
#   THREADS=4         worker threads per example
#   FERRIC=path       use this binary (absolute path) instead of building target/release/ferric
#   PYTHON=python3    interpreter for `make python`

ROOT    := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
OUT     ?= $(ROOT)/target/examples
BUILT   := $(ROOT)/target/release/ferric
FERRIC  ?= $(BUILT)
PYTHON  ?= python3
TIMEOUT ?= 600
THREADS ?= 4
ONLY    ?= %
SKIP    ?= water-rhf-cuest

SHELL := /bin/bash
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export RAYON_NUM_THREADS := $(THREADS)
# The terf/terfc examples need these tables, which ship with the repository.
export FERRIC_TERF_TABLE_DIR ?= $(ROOT)/terf-tables

names    = $(filter-out $(SKIP),$(filter $(ONLY),$(patsubst $(ROOT)/examples/%$(1),%,$(wildcard $(2)))))
TOMLS   := $(call names,.toml,$(ROOT)/examples/*.toml $(ROOT)/examples/full/*.toml)
SCRIPTS := $(call names,.py,$(ROOT)/examples/python/*.py)

.PHONY: all python list build

# $(1): the command. Writes <name>.log, and <name>.ok only on success, so a failure is retried.
# An earlier <name>.ok is backdated first, so it cannot stand in for a rerun that fails.
# Inputs name their files relative to the repository root, so everything runs there.
define run
@mkdir -p "$(@D)"; cd "$(ROOT)"; start=$$SECONDS; \
if [ -e "$@" ]; then touch -t 197001020000 "$@"; fi; \
timeout $(TIMEOUT) $(1) > "$(@:.ok=.log)" 2>&1; rc=$$?; t=$$((SECONDS - start)); \
if [ $$rc -eq 0 ]; then echo "ok       $$t s  $*"; echo "$$t s" > "$@"; \
elif [ $$rc -eq 124 ]; then echo "TIMEOUT  $$t s  $*"; \
else echo "FAILED   $$t s  $*  ($(@:.ok=.log))"; fi
endef

# $(1): names; $(2): source suffix. An example passed if its .ok is newer than its source.
define summary
@bad=0; for n in $(foreach n,$(1),"$(n)"); do \
[ "$(OUT)/$$n.ok" -nt "$(ROOT)/examples/$$n$(2)" ] || { echo "not passed: $$n"; bad=$$((bad + 1)); }; done; \
echo "$(words $(1)) examples, $$bad not passed"; [ $$bad -eq 0 ]
endef

all: $(foreach n,$(TOMLS),$(OUT)/$(n).ok)
	$(call summary,$(TOMLS),.toml)
	@echo "skipped: $(or $(SKIP),none)"

python: $(foreach n,$(SCRIPTS),$(OUT)/$(n).ok)
	$(call summary,$(SCRIPTS),.py)

$(OUT)/%.ok: $(ROOT)/examples/%.toml | $(if $(filter $(BUILT),$(FERRIC)),build)
	$(call run,"$(FERRIC)" "$<")

$(OUT)/%.ok: $(ROOT)/examples/%.py
	$(call run,"$(PYTHON)" "$<")

build:
	cd "$(ROOT)" && cargo build --release --locked --bin ferric

list:
	@printf '%s\n' $(foreach n,$(TOMLS) $(SCRIPTS),"$(n)")
