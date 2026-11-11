#!/bin/sh
# Plain residual chain: every block reads only the block below it. This is the control arm
# of every ablation here, so it adds no flags at all — the reference model lives in run.sh.
PRESET=base
PRESET_NOTE="plain residual chain"
EXTRA_FLAGS=""
PRESET_STEPS=2000
. "$(dirname -- "$0")/run.sh" "$@"
