#!/bin/sh
# The looped-depth A/B, one arm at a time, on the book corpus at vocabulary 256.
#
#   ./experiments/loop_ab.sh            # every arm that has not finished
#   ./experiments/loop_ab.sh L4         # one arm
#   FORCE=1 ./experiments/loop_ab.sh    # rerun even the arms whose log says it finished
#
# Arms: dense depth (D1, D2, D4 = 1, 2, 4 distinct blocks) against looped depth at equal block
# applications (L2, L3, L4 = one block applied 2, 3, 4 times), then the three ablations of L4.
# Every arm: the same seed, the same 2000 optimizer steps, the same 2048 * 1000 tokens, the same
# held-out batches, and AdamW with the same schedule. The only thing that differs is the graph.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

ARMS="${1:-D1 D2 D4 L2 L3 L4 L4_no_inject L4_no_gates L4_no_boundary}"
FORCE="${FORCE:-0}"
BIN=target/release/PolarisThink

[ -x "$BIN" ] || { echo "build first: cargo build --release"; exit 2; }

mkdir -p experiments/loop_ab/checkpoints
for arm in $ARMS; do
    cfg="experiments/loop_ab/$arm.toml"
    log="experiments/loop_ab/$arm.log"
    [ -f "$cfg" ] || { echo "no config $cfg"; exit 2; }
    if [ "$FORCE" != 1 ] && [ -f "$log" ] && grep -q "Training Loop Successfully Completed" "$log"; then
        echo "skip $arm (already finished)"
        continue
    fi
    echo "=== $arm ==="
    "$BIN" train --config "$cfg" > "$log" 2>&1 || {
        echo "!!! $arm failed; tail of $log:"
        tail -20 "$log"
        exit 1
    }
    grep -E "EVAL step" "$log" | tail -2
    tail -3 "$log"
done

echo
echo "report: python experiments/loop_ab_report.py"
