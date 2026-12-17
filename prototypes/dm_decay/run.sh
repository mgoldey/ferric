#!/bin/bash
# usage: run.sh <cmd...>  (env + limits for all jobs here)
source /home/user/ferric/prototypes/pari_lr/env.sh
[ -n "$RT" ] && export RAYON_NUM_THREADS=$RT
ulimit -v 6000000
exec "$@"
