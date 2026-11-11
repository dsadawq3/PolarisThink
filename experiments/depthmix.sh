#!/bin/sh
# Learned depth mixing: every block reads a weighted sum of all earlier block outputs instead
# of only the one below it (DenseFormer / Block-AttnRes family). The weights start at identity,
# so the untrained model is exactly the residual chain and the comparison against base is clean.
PRESET=depthmix
PRESET_NOTE="learned depth mixing"
EXTRA_FLAGS="--depth-mix"
PRESET_STEPS=4000
. "$(dirname -- "$0")/run.sh" "$@"
