# Run every example input and report which ones pass.
#
#   make -C examples            all TOML inputs, then a summary
#   make -C examples small      methods/ and approximations/ only: seconds each, energies checked
#   make -C examples python     python/ and methods/*/python.py, energies checked (needs `import ferric`)
#   make -C examples list       what would run
#   make -C examples -B         run everything again
#
# An example with a row in expected.txt must also print that number within its tolerance. `small`
# and `python` need a row for each of their files, and a file for each row. They can be combined.
#
# Finished examples are skipped on the next run; a failed, timed-out or edited one runs again.
# An input with a generated fitting basis ("accd", "acd") needs a libint2 that takes Cartesian
# auxiliary functions. The published wheels' does not; there ferric refuses the input, and it is
# reported as skipped, not as passed. Any other error is a failure.
# Logs go to target/examples/. The exit status is nonzero if any example did not pass.
#
#   ONLY=water-r%     only names matching this make pattern (% is the wildcard), e.g. ONLY=full/%
#   SKIP=             names to leave out; the default is the one that needs a --features cuest build
#   SHARD=1/3         only every third name, starting at the first; 2/3 and 3/3 run the others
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
# macOS has no `timeout`: Perl's alarm ends the run there (142 = 128 + SIGALRM).
LIMIT   ?= $(if $(shell command -v timeout),timeout $(TIMEOUT),perl -e 'alarm shift; exec @ARGV' $(TIMEOUT))
THREADS ?= 4
ONLY    ?= %
SKIP    ?= water-rhf-cuest
SHARD   ?= 1/1

SHELL := /bin/bash
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export RAYON_NUM_THREADS := $(THREADS)
# The terf/terfc examples need these tables, which ship with the repository.
export FERRIC_TERF_TABLE_DIR ?= $(ROOT)/terf-tables

# $(1): suffix; $(2): patterns below examples/. `pick` applies ONLY, SKIP and SHARD to a list.
names    = $(sort $(patsubst $(ROOT)/examples/%$(1),%,$(wildcard $(addprefix $(ROOT)/examples/,$(2)))))
pick     = $(shell printf '%s\n' $(foreach n,$(filter-out $(SKIP),$(filter $(ONLY),$(1))),"$(n)") | \
             awk -v shard="$(SHARD)" 'BEGIN { split(shard, s, "/") } NF && NR % s[2] == s[1] % s[2]')
SMALLEST := $(call names,.toml,methods/*/*.toml approximations/*/*.toml)
EVERY_PY := $(call names,.py,python/*.py methods/*/python.py)
TOMLS   := $(call pick,$(call names,.toml,*.toml full/*.toml) $(SMALLEST))
SMALL   := $(call pick,$(SMALLEST))
SCRIPTS := $(call pick,$(EVERY_PY))

.PHONY: all small python table list build

# $(1): example name; $(2): its log. Compares the log with the row of expected.txt, if there is one.
# A label is the start of a line with runs of spaces collapsed; the last match counts.
define check
awk -v name="$(1)" 'function flat() { gsub(/[ \t]+/, " "); sub(/^ /, "") } { flat() } \
FNR == NR { if ($$1 == name) { found = 1; want = $$2; tol = $$3; label = $$0; \
for (i = 0; i < 3; i++) sub(/^[^ ]+ /, "", label); label = label " " } next } \
found && index($$0, label) == 1 { v = substr($$0, length(label) + 1); sub(/^\[/, "", v); split(v, f, " "); got = f[1] } \
END { if (!found) exit 0; d = got - want; if (d < 0) d = -d; \
if (got == "" || !(d <= tol + 0)) { \
printf "expected %s %s within %s, got %s\n", label, want, tol, (got == "" ? "no such line" : got); exit 1 } }' \
"$(ROOT)/examples/expected.txt" "$(2)"
endef

# $(1): the source; $(2): its log. True if ferric refused the generated fitting basis the source
# names because the linked libint2 has only spherical auxiliary functions.
define unavailable
grep -Eq '^[^#]*= *"(acd|accd)"' "$(1)" && grep -q 'has only spherical auxiliary functions' "$(2)"
endef

# $(1): the command. Writes <name>.log, and <name>.ok only on success, so a failure is retried.
# An earlier <name>.ok is backdated first, so it cannot stand in for a rerun that fails.
# Inputs name their files relative to the repository root, so everything runs there.
define run
@mkdir -p "$(@D)"; cd "$(ROOT)"; start=$$SECONDS; \
rm -f "$(@:.ok=.skip)"; if [ -e "$@" ]; then touch -t 197001020000 "$@"; fi; \
$(LIMIT) $(1) > "$(@:.ok=.log)" 2>&1; rc=$$?; t=$$((SECONDS - start)); \
if [ $$rc -eq 0 ] && ! $(call check,$*,$(@:.ok=.log)) >> "$(@:.ok=.log)"; then \
echo "WRONG    $$t s  $*  ($$(tail -1 "$(@:.ok=.log)"))"; \
elif [ $$rc -ne 0 ] && $(call unavailable,$<,$(@:.ok=.log)); then \
echo "skipped  $$t s  $*  (this libint2 has only spherical auxiliary functions)"; touch "$(@:.ok=.skip)"; \
elif [ $$rc -eq 0 ]; then echo "ok       $$t s  $*"; echo "$$t s" > "$@"; \
elif [ $$rc -eq 124 ] || [ $$rc -eq 142 ]; then echo "TIMEOUT  $$t s  $*"; \
else echo "FAILED   $$t s  $*  ($(@:.ok=.log))"; fi
endef

# $(1): names; $(2): source suffix. An example passed (or was skipped) if its .ok (.skip) exists and its source is not newer.
# (Not "the .ok is newer": the bash of macOS compares whole seconds, and a quick run takes less.)
define summary
@bad=0; skipped=0; for n in $(foreach n,$(1),"$(n)"); do src="$(ROOT)/examples/$$n$(2)"; \
if [ -e "$(OUT)/$$n.skip" ] && ! [ "$$src" -nt "$(OUT)/$$n.skip" ]; then \
echo "skipped, needs Cartesian auxiliary functions in libint2: $$n"; skipped=$$((skipped + 1)); continue; fi; \
[ -e "$(OUT)/$$n.ok" ] && ! [ "$$src" -nt "$(OUT)/$$n.ok" ] || { echo "not passed: $$n"; bad=$$((bad + 1)); }; done; \
echo "$(words $(1)) examples, $$bad not passed, $$skipped skipped"; [ $$bad -eq 0 ]
endef

all: $(foreach n,$(TOMLS),$(OUT)/$(n).ok)
	$(call summary,$(TOMLS),.toml)
	@echo "skipped: $(or $(SKIP),none)"

small: table $(foreach n,$(SMALL),$(OUT)/$(n).ok)
	$(call summary,$(SMALL),.toml)

python: table $(foreach n,$(SCRIPTS),$(OUT)/$(n).ok)
	$(call summary,$(SCRIPTS),.py)

$(OUT)/%.ok: $(ROOT)/examples/%.toml | $(if $(filter $(BUILT),$(FERRIC)),build)
	$(call run,"$(FERRIC)" "$<")

$(OUT)/%.ok: $(ROOT)/examples/%.py
	$(call run,"$(PYTHON)" "$<")

# A changed table reruns the examples it lists, not the long ones.
$(foreach n,$(SMALLEST) $(EVERY_PY),$(OUT)/$(n).ok): $(ROOT)/examples/expected.txt

# The rows of expected.txt and the files they are for are the same names, each once.
table:
	@awk 'FNR == NR { if (NF) file[$$1]; next } NF && !/^#/ { row[$$1]++ } \
	END { for (n in file) if (row[n] != 1) { print "expected.txt: " row[n] + 0 " rows for " n; bad = 1 } \
	for (n in row) if (!(n in file)) { print "expected.txt: no example " n; bad = 1 } exit bad }' \
	<(printf '%s\n' $(foreach n,$(SMALLEST) $(EVERY_PY),"$(n)")) "$(ROOT)/examples/expected.txt"

build:
	cd "$(ROOT)" && cargo build --release --locked --bin ferric

list:
	@printf '%s\n' $(foreach n,$(TOMLS) $(SCRIPTS),"$(n)")
