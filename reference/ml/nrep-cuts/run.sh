#!/bin/bash
source /home/user/ferric-ml/env.sh
export PYTHONPATH=/home/user/ferric/.claude/worktrees/ms-nrep-cuts/reference/ml/nrep-cuts:/home/user/ferric/.claude/worktrees/ms-nrep-cuts/reference/ml/dual-cert:/home/user/ferric-ml/ms-dual-cert/deps:$PYTHONPATH
export PYTHONWARNINGS=ignore
cd /home/user/ferric/.claude/worktrees/ms-nrep-cuts/reference/ml/nrep-cuts
exec /usr/bin/python3 "$@"
