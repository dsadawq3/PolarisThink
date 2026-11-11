#!/bin/sh
# Two micro-batches per optimizer step: the same 32768-token update as a forward+backward at
# double the batch, without the activation buffer that a batch of 32 would need. The duty cap
# keeps the card below its throttle point while the accumulated step runs longer.
PRESET=accum
PRESET_NOTE="grad accumulation 2, duty 80%"
EXTRA_FLAGS="--accum 2 --gpu-duty 80"
PRESET_STEPS=2000
. "$(dirname -- "$0")/run.sh" "$@"
