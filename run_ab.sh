#!/bin/sh
# Legacy name for the depth-mixing pair, kept because remote bundles and older notes call it.
#
#   ./run_ab.sh [seeds] [steps] [eval_batches]
#
# It now runs the `depthmix` preset through experiments/run.sh, which writes
# experiments/runs/depthmix_s<N>.log/.jsonl and prints the paired report against `base`
# (run ./experiments/base.sh once to have a baseline).
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$HERE/experiments/run.sh" depthmix "$@"
