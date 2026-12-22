# Cross-code timing harness: build the image, stage ferric into it, run.
#
#   make benchmarks            full timing set (heavy: hours, all THREADS cores)
#   make smoke                 one water, one thread, every code (seconds)
#   make shell                 interactive shell in the image
#
# ferric comes out of the repository's own Dockerfile (image ferric-base), so
# the binary under test is the one that file builds from this checkout.

IMAGE ?= ferric-crosscode
BASE_IMAGE ?= ferric-base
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

# Run as the calling user so files written to the bind mount are not root's.
# NWChem's shared-memory segments need far more than Docker's 64 MB /dev/shm
# (the 96-atom run aborts in ARMCI gmr_create without this).
RUN_FLAGS := --rm --init --user $(shell id -u):$(shell id -g) \
	--shm-size=8g -e THREADS=$(THREADS) -v $(CURDIR):/work -w /work

.PHONY: all build-base extract-ferric build run shell smoke benchmarks clean

all: build

build-base:
	cd $(FERRIC_ROOT) && $(DOCKER) build -f Dockerfile -t $(BASE_IMAGE) .

# Copy the ferric binary and its two private libraries out of the base image.
extract-ferric: build-base
	-$(DOCKER) rm -f ferric-extract
	rm -rf $(STAGE)
	mkdir -p $(STAGE)/bin $(STAGE)/lib
	$(DOCKER) create --name ferric-extract $(BASE_IMAGE)
	$(DOCKER) cp -L ferric-extract:/usr/local/bin/ferric $(STAGE)/bin/ferric
	$(DOCKER) cp -L ferric-extract:/opt/libint2/lib/libint2.so $(STAGE)/lib/libint2.so
	$(DOCKER) cp -L ferric-extract:/opt/libxc/lib/libxc.so.15 $(STAGE)/lib/libxc.so.15
	$(DOCKER) rm ferric-extract
	chmod +x $(STAGE)/bin/ferric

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

benchmarks: build
	$(DOCKER) run $(RUN_FLAGS) $(IMAGE) bash -ec '\
		python3 tools/run_timings.py inputs $(RESULTS) "$(CASES)" "$(CODES)" "$(NS)" \
			--repeat-under 20 --timeout $(TIMEOUT); \
		python3 tools/run_nwchem_compare.py inputs results-nwchem.json pbe0-exact 3; \
		python3 tools/run_nwchem_compare.py inputs results-nwchem-link.json pbe0-exact-link 3'

clean:
	rm -rf $(STAGE)
