#!/bin/sh
# The "keep using the machine" profile: a long run at 70% duty with a full cooldown every 200
# steps, which is roughly one long pause a minute on this card. Wall clock to the same step is
# about 1.4x the unthrottled run, so this profile is for training overnight next to other work,
# not for a comparison at equal wall clock — compare it at equal tokens (the paired column).
PRESET=cool
PRESET_NOTE="long run, duty 70%, cooldown 8 s every 200 steps"
EXTRA_FLAGS="--gpu-duty 70 --cooldown-every 200 --cooldown-ms 8000"
PRESET_STEPS=20000
PRESET_EVAL_EVERY=500
. "$(dirname -- "$0")/run.sh" "$@"
