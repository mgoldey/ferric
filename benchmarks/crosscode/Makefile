# Cross-code timing harness: build the image, stage ferric into it, run.
#
#   make benchmarks            full timing set (heavy: hours, all THREADS cores)
#   make smoke                 one water, one thread, every code (seconds)
#   make parity                energy checks against PySCF, Psi4 and NWChem
#   make ci-timings            short water-chain series (n = NS), into $(OUT)/
#   make shell                 interactive shell in the image
#
# ferric comes out of the repository's own Dockerfile (stage ferric-payload), so
# the binary under test is the one that file builds from this checkout.
# JOBS caps its compile jobs.

IMAGE ?= ferric-crosscode
DOCKER ?= docker
FERRIC_ROOT ?= ../..
STAGE := ferric

# Threads per run (ferric rayon, PySCF/Psi4 OpenMP, NWChem MPI ranks).
THREADS ?= 4
# Wall-time cap per single run, seconds; a run over it is recorded as failed.
TIMEOUT ?= 7200
CASES ?= pbe0-df,pbe0-exact,pbe0-exact-link,rimp2
CODES ?= ferric,pyscf,psi4,nwchem
NS ?= 1,2,4,8,16,32
RESULTS ?= results.json
# Where parity and ci-timings write; ignored by git.
OUT ?= out
# Extra `docker run` flags, e.g. -e OPENBLAS_CORETYPE=Haswell.
EXTRA_RUN_FLAGS ?=

# Run as the calling user so files written to the bind mount are not root's.
# NWChem's shared-memory segments need far more than Docker's 64 MB /dev/shm
# (the 96-atom run aborts in ARMCI gmr_create without this).
RUN_FLAGS := --rm --init --user $(shell id -u):$(shell id -g) \
	--shm-size=8g -e THREADS=$(THREADS) -v $(CURDIR):/work -w /work $(EXTRA_RUN_FLAGS)

.PHONY: all extract-ferric build run shell smoke parity ci-timings benchmarks clean

all: build

# Export the ferric binary and its two private libraries from the repository's
# Dockerfile (stage ferric-payload) into $(STAGE)/. `make build` copies whatever
# is in $(STAGE)/, so a ferric built some other way can be put there instead.
extract-ferric:
	rm -rf $(STAGE)
	cd $(FERRIC_ROOT) && DOCKER_BUILDKIT=1 $(DOCKER) build --target ferric-payload \
		$(if $(JOBS),--build-arg JOBS=$(JOBS)) \
		--output type=local,dest=$(CURDIR)/$(STAGE) .

# The image copies $(STAGE)/, so it must exist; stage it once if it does not.
# `make extract-ferric build` refreshes ferric after a source change.
$(STAGE)/bin/ferric:
	$(MAKE) extract-ferric

build: $(STAGE)/bin/ferric
	$(DOCKER) build -t $(IMAGE) .

run shell: build
	$(DOCKER) run -it $(RUN_FLAGS) $(IMAGE) /bin/bash

# Every code on one water with one thread; results go to a scratch file.
smoke: build
	$(DOCKER) run $(RUN_FLAGS) -e THREADS=1 $(IMAGE) \
		python3 tools/run_timings.py inputs /tmp/smoke.json \
		"pbe0-df,pbe0-exact,rimp2" "$(CODES)" "1" --repeats 1 --require-ok

# Unit checks of the runner, then every committed parity input in all four codes.
parity: build
	$(DOCKER) run $(RUN_FLAGS) -e PYTHONDONTWRITEBYTECODE=1 $(IMAGE) bash -ec '\
		python3 -m unittest discover -s tools; \
		python3 tools/compare.py inputs $(OUT) --check'

# Finished rows would be skipped, so the results file starts empty. The table is
# written even when a run failed; the target still fails then.
ci-timings: build
	mkdir -p $(OUT)
	rm -f $(OUT)/timings.json
	$(DOCKER) run $(RUN_FLAGS) $(IMAGE) bash -c '\
		python3 tools/run_timings.py inputs $(OUT)/timings.json \
			"pbe0-df,pbe0-exact,rimp2" "$(CODES)" "$(NS)" \
			--repeats 1 --timeout $(TIMEOUT) --require-ok; rc=$$?; \
		python3 tools/summarize.py $(OUT)/timings.json > $(OUT)/timings.md; \
		cat $(OUT)/timings.md; exit $$rc'

benchmarks: build
	$(DOCKER) run $(RUN_FLAGS) $(IMAGE) bash -ec '\
		python3 tools/run_timings.py inputs $(RESULTS) "$(CASES)" "$(CODES)" "$(NS)" \
			--repeat-under 20 --timeout $(TIMEOUT); \
		python3 tools/run_nwchem_compare.py inputs results-nwchem.json pbe0-exact 3; \
		python3 tools/run_nwchem_compare.py inputs results-nwchem-link.json pbe0-exact-link 3'

clean:
	rm -rf $(STAGE) $(OUT)
