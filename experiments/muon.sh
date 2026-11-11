#!/bin/sh
# Muon on the hidden matrices, AdamW on embeddings, norms and the head, which is the split
# Muon is meant for. On this card Muon costs about a quarter more wall clock per step
# (Newton-Schulz runs on the same GEMMs), so judge it on the loss curve, not on tok/s.
PRESET=muon
PRESET_NOTE="Muon on hidden matrices, lr 2e-2"
EXTRA_FLAGS="--muon-lr 2e-2"
PRESET_STEPS=2000
. "$(dirname -- "$0")/run.sh" "$@"
