#!/bin/bash
export NREP_REDUCE=pivot NREP_SOLVER=SCS NREP_TOL=1e-5 NREP_TAG=scs
exec nice -n 5 /home/user/ferric-ml/ms-nrep-cuts/run.sh -u "$@"
