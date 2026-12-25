# Run every example input and report which ones pass.
#
#   make -C examples            all TOML inputs, then a summary
#   make -C examples small      methods/ and approximations/ only: seconds each, energies checked
#   make -C examples python     python/ and methods/*/python.py (needs `import ferric`)
#   make -C examples list       what would run
#   make -C examples -B         run everything again
#
# An example with a row in expected.txt must also print that number within its tolerance.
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

ifeq ($(MAKECMDGOALS),small)
ONLY := methods/% approximations/%
endif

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
TOMLS   := $(call names,.toml,$(ROOT)/examples/*.toml $(ROOT)/examples/full/*.toml \
             $(ROOT)/examples/methods/*/*.toml $(ROOT)/examples/approximations/*/*.toml)
SCRIPTS := $(call names,.py,$(ROOT)/examples/python/*.py $(ROOT)/examples/methods/*/python.py)

.PHONY: all small python list build

# $(1): example name; $(2): its log. Compares the log with the row of expected.txt, if there is one.
# A label is the start of a line with runs of spaces collapsed; the last match counts.
define check
awk -v name="$(1)" 'function flat() { gsub(/[ \t]+/, " "); sub(/^ /, "") } { flat() } \
FNR == NR { if ($$1 == name) { found = 1; want = $$2; tol = $$3; label = $$0; \
for (i = 0; i < 3; i++) sub(/^[^ ]+ /, "", label); label = label " " } next } \
found && index($$0, label) == 1 { split(substr($$0, length(label) + 1), f, " "); got = f[1] } \
END { if (!found) exit 0; d = got - want; if (d < 0) d = -d; \
if (got == "" || !(d <= tol + 0)) { \
printf "expected %s %s within %s, got %s\n", label, want, tol, (got == "" ? "no such line" : got); exit 1 } }' \
"$(ROOT)/examples/expected.txt" "$(2)"
endef

# $(1): the command. Writes <name>.log, and <name>.ok only on success, so a failure is retried.
# An earlier <name>.ok is backdated first, so it cannot stand in for a rerun that fails.
# Inputs name their files relative to the repository root, so everything runs there.
define run
@mkdir -p "$(@D)"; cd "$(ROOT)"; start=$$SECONDS; \
if [ -e "$@" ]; then touch -t 197001020000 "$@"; fi; \
timeout $(TIMEOUT) $(1) > "$(@:.ok=.log)" 2>&1; rc=$$?; t=$$((SECONDS - start)); \
if [ $$rc -eq 0 ] && ! $(call check,$*,$(@:.ok=.log)) >> "$(@:.ok=.log)"; then \
echo "WRONG    $$t s  $*  ($$(tail -1 "$(@:.ok=.log)"))"; \
elif [ $$rc -eq 0 ]; then echo "ok       $$t s  $*"; echo "$$t s" > "$@"; \
elif [ $$rc -eq 124 ]; then echo "TIMEOUT  $$t s  $*"; \
else echo "FAILED   $$t s  $*  ($(@:.ok=.log))"; fi
endef

# $(1): names; $(2): source suffix. An example passed if its .ok is newer than its source.
define summary
@bad=0; for n in $(foreach n,$(1),"$(n)"); do \
[ "$(OUT)/$$n.ok" -nt "$(ROOT)/examples/$$n$(2)" ] || { echo "not passed: $$n"; bad=$$((bad + 1)); }; done; \
echo "$(words $(1)) examples, $$bad not passed"; [ $$bad -eq 0 ]
endef

all small: $(foreach n,$(TOMLS),$(OUT)/$(n).ok)
	$(call summary,$(TOMLS),.toml)
	@echo "skipped: $(or $(SKIP),none)"

python: $(foreach n,$(SCRIPTS),$(OUT)/$(n).ok)
	$(call summary,$(SCRIPTS),.py)

$(OUT)/%.ok: $(ROOT)/examples/%.toml | $(if $(filter $(BUILT),$(FERRIC)),build)
	$(call run,"$(FERRIC)" "$<")

$(OUT)/%.ok: $(ROOT)/examples/%.py
	$(call run,"$(PYTHON)" "$<")

# A changed table reruns the examples it lists, not the long ones.
$(filter $(OUT)/methods/% $(OUT)/approximations/%,$(foreach n,$(TOMLS) $(SCRIPTS),$(OUT)/$(n).ok)): $(ROOT)/examples/expected.txt

build:
	cd "$(ROOT)" && cargo build --release --locked --bin ferric

list:
	@printf '%s\n' $(foreach n,$(TOMLS) $(SCRIPTS),"$(n)")
