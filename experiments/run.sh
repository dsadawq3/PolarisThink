#!/bin/sh
# One entry point for every training experiment.
#
#   ./experiments/run.sh depthmix --seeds 3 --steps 4000 --eval-batches 4
#   ./experiments/depthmix.sh --seeds 3          (a preset does the same)
#
# A preset is a shell file in this directory that sets PRESET, EXTRA_FLAGS and optionally
# PRESET_STEPS / PRESET_EVAL_EVERY, then sources this file. A preset turns knobs that are all
# plain `train` flags, so a run can be reproduced from its log alone.
#
# Runs are paired: the same --seed gives the same init and the same batch order, so seed S of
# two presets yields one paired difference instead of two independent samples. The harness
# loops the seeds, keeps finished ones, and prints the paired report at the end.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
cd "$ROOT"

usage() {
    cat <<'EOF'
usage: experiments/run.sh <preset> [options]
       experiments/<preset>.sh [options]

presets: base  depthmix  muon  accum  cool

options:
  --seeds N          paired seeds 1..N (default 3)
  --steps M          optimizer steps per run (default: the preset's PRESET_STEPS, else 2000)
  --eval-batches K   held-out batches averaged at each evaluation (default 4)
  --eval-every N     evaluate every N steps (default 250)
  --log-every N      write a metrics row every N steps (default 50)
  --fresh            delete this preset's runs before starting
  --report-only      print the paired report and exit without touching the GPU
  -h, --help         this text

The old positional form still works, because remote bundles call it: `run.sh depthmix 3 4000 4`
means seeds=3, steps=4000, eval-batches=4.

Runs land in experiments/runs/<preset>_s<seed>.log and .jsonl. A seed whose log already ends
with the completion line is skipped; a killed seed is restarted from step 1, because the trainer
has no mid-run resume and appending to its old .jsonl would duplicate steps.
EOF
}

die() {
    printf 'run.sh: %s\n' "$*" >&2
    exit 2
}

# ---- preset dispatch -------------------------------------------------------
# Without a preset the first word names one. The preset then sets PRESET and re-enters this
# file; the second entry falls through to the body below.
if [ -z "${PRESET:-}" ]; then
    [ "$#" -gt 0 ] || { usage; exit 2; }
    case "$1" in
        -h|--help) usage; exit 0 ;;
        # An option before the preset means the caller forgot the preset name.
        -*) die "name a preset first: experiments/run.sh <preset> [options]" ;;
    esac
    preset_name=$1
    shift
    preset_file="$HERE/$preset_name.sh"
    [ -f "$preset_file" ] || die "no preset '$preset_name' in $HERE (base, depthmix, muon, accum, cool)"
    . "$preset_file" "$@"
    if [ "${EXPERIMENT_RAN:-0}" -eq 1 ]; then
        exit 0
    fi
    die "preset '$preset_name' set PRESET but did not source experiments/run.sh"
fi

# Reached once PRESET is set, whether the preset was executed directly or named on the
# command line above.
EXPERIMENT_RAN=1
EXTRA_FLAGS=${EXTRA_FLAGS:-}

# ---- options ---------------------------------------------------------------
SEEDS=3
STEPS=
EVAL_BATCHES=4
EVAL_EVERY=
LOG_EVERY=50
FRESH=0
REPORT_ONLY=0

# Legacy positionals: seeds, steps, eval batches.
if [ "$#" -gt 0 ]; then
    case "$1" in
        -*) ;;
        *)  SEEDS=$1
            shift
            if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then STEPS=$1; shift; fi
            if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then EVAL_BATCHES=$1; shift; fi
            ;;
    esac
fi

while [ "$#" -gt 0 ]; do
    case "$1" in
        --seeds)        [ "$#" -ge 2 ] || die "--seeds needs a value";        SEEDS=$2; shift 2 ;;
        --steps)        [ "$#" -ge 2 ] || die "--steps needs a value";        STEPS=$2; shift 2 ;;
        --eval-batches) [ "$#" -ge 2 ] || die "--eval-batches needs a value"; EVAL_BATCHES=$2; shift 2 ;;
        --eval-every)   [ "$#" -ge 2 ] || die "--eval-every needs a value";   EVAL_EVERY=$2; shift 2 ;;
        --log-every)    [ "$#" -ge 2 ] || die "--log-every needs a value";    LOG_EVERY=$2; shift 2 ;;
        --fresh)        FRESH=1; shift ;;
        --report-only)  REPORT_ONLY=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "unknown option '$1' (try --help)" ;;
    esac
done

for pair in "seeds:$SEEDS" "eval-batches:$EVAL_BATCHES" "log-every:$LOG_EVERY"; do
    name=${pair%%:*}
    value=${pair#*:}
    case "$value" in
        ''|*[!0-9]*) die "--$name must be a positive integer, got '$value'" ;;
    esac
    [ "$value" -gt 0 ] || die "--$name must be greater than zero"
done
[ "$SEEDS" -ge 1 ] || die "--seeds must be at least 1"

STEPS=${STEPS:-${PRESET_STEPS:-2000}}
EVAL_EVERY=${EVAL_EVERY:-${PRESET_EVAL_EVERY:-250}}
case "$STEPS" in
    ''|*[!0-9]*) die "--steps must be a positive integer, got '$STEPS'" ;;
esac
case "$EVAL_EVERY" in
    ''|*[!0-9]*) die "--eval-every must be a positive integer, got '$EVAL_EVERY'" ;;
esac
[ "$STEPS" -gt 0 ] || die "--steps must be greater than zero"
[ "$EVAL_EVERY" -gt 0 ] || die "--eval-every must be greater than zero: the paired report reads EVAL lines"

RUNS="$HERE/runs"
mkdir -p "$RUNS"

# On Windows `python3` is often the Store stub that prints "Python" and exits 49, so a bare
# `command -v` is not enough: the candidate has to actually run.
PY=
for candidate in python python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
        PY=$candidate
        break
    fi
done

# ---- binary ----------------------------------------------------------------
BIN=${POLARIS_BIN:-}
if [ -z "$BIN" ]; then
    for candidate in "$ROOT/target/release/PolarisThink" "$ROOT/target/release/PolarisThink.exe"; do
        if [ -x "$candidate" ]; then BIN=$candidate; break; fi
    done
fi
if [ -z "$BIN" ] && [ "$REPORT_ONLY" -eq 0 ]; then
    printf '=== target/release/PolarisThink is missing, building\n'
    ( cd "$ROOT" && cargo build --release )
    for candidate in "$ROOT/target/release/PolarisThink" "$ROOT/target/release/PolarisThink.exe"; do
        if [ -x "$candidate" ]; then BIN=$candidate; break; fi
    done
    [ -n "$BIN" ] || die "cargo build --release finished but no binary appeared"
fi

printf '=== preset %s | %s | steps %s | seeds 1..%s | eval every %s x %s batches\n' \
    "$PRESET" "${PRESET_NOTE:-no note}" "$STEPS" "$SEEDS" "$EVAL_EVERY" "$EVAL_BATCHES"
if [ -n "$EXTRA_FLAGS" ]; then
    printf '=== flags %s\n' "$EXTRA_FLAGS"
fi

# ---- seeds ---------------------------------------------------------------
FAILED=0
seed=1
while [ "$seed" -le "$SEEDS" ]; do
    log="$RUNS/${PRESET}_s${seed}.log"
    jsonl="$RUNS/${PRESET}_s${seed}.jsonl"

    if [ "$FRESH" -eq 1 ]; then
        rm -f "$log" "$jsonl"
    fi

    if [ "$REPORT_ONLY" -eq 0 ]; then
        if [ -f "$log" ] && tail -n 3 -- "$log" | grep -q "Training Loop Successfully Completed"; then
            printf '=== %s seed=%s already finished, skipping\n' "$PRESET" "$seed"
        else
            # A killed run leaves a partial .jsonl and its steps would interleave with the
            # fresh ones, so the restart owns the file from scratch.
            rm -f "$jsonl"
            printf '=== %s seed=%s steps=%s eval=%s flags=[%s] started %s\n' \
                "$PRESET" "$seed" "$STEPS" "$EVAL_EVERY" "$EXTRA_FLAGS" \
                "$(date '+%Y-%m-%d %H:%M:%S')" > "$log"

            set +e
            "$BIN" train \
                --data-file "$ROOT/data_train_lit2048.bin" \
                --bpe-assets "$ROOT/bpe_assets_2048.json" \
                --eval-file "$ROOT/data_val_2048.bin" \
                --hidden-dim 192 --intermediate-dim 512 --num-layers 6 --num-heads 6 \
                --seq-len 256 --batch-size 16 \
                --steps "$STEPS" --lr 2e-3 --lr-min 1e-4 --warmup-steps 100 \
                --log-every "$LOG_EVERY" --save-every 999999 \
                --checkpoint-dir "$ROOT/checkpoints_ab/${PRESET}_s${seed}" \
                --eval-every "$EVAL_EVERY" --eval-batches "$EVAL_BATCHES" \
                --metrics-file "$jsonl" --seed "$seed" \
                $EXTRA_FLAGS >>"$log" 2>&1
            rc=$?
            set -e

            if [ "$rc" -ne 0 ]; then
                FAILED=$((FAILED + 1))
                printf '%s\n' "--- $PRESET seed=$seed FAILED (exit $rc), last lines of $log:" >&2
                tail -n 5 -- "$log" >&2
            elif ! tail -n 3 -- "$log" | grep -q "Training Loop Successfully Completed"; then
                FAILED=$((FAILED + 1))
                printf '%s\n' "--- $PRESET seed=$seed stopped without the completion line, see $log" >&2
            else
                grep -E "EVAL step=" "$log" | sed "s/^/[$PRESET s$seed] /" || true
            fi
        fi
    fi

    seed=$((seed + 1))
done

# ---- report --------------------------------------------------------------
SEED_LIST=""
seed=1
while [ "$seed" -le "$SEEDS" ]; do
    SEED_LIST="$SEED_LIST$seed,"
    seed=$((seed + 1))
done
SEED_LIST=${SEED_LIST%,}

if [ "$PRESET" = "base" ]; then
    printf '\n=== base is the control arm; run a preset to get the paired report:\n'
    printf '    ./experiments/run.sh <preset> --seeds %s\n' "$SEEDS"
else
    if [ -f "$RUNS/base_s1.log" ]; then
        printf '\n=== PAIRED REPORT (%s - base), nats of held-out cross-entropy\n' "$PRESET"
        if [ -n "$PY" ]; then
            "$PY" "$HERE/report.py" base "$PRESET" --dir "$RUNS" --seeds "$SEED_LIST" || true
        else
            printf '  no working python found; run experiments/report.py yourself when there is one\n'
        fi
    else
        printf '\n=== no base runs in %s yet: run ./experiments/base.sh first for a paired report\n' "$RUNS"
    fi
fi

if [ "$FAILED" -gt 0 ]; then
    printf '\n=== %s: %s seed run(s) failed\n' "$PRESET" "$FAILED" >&2
    exit 1
fi

printf '\n=== %s: done, runs in %s\n' "$PRESET" "$RUNS"
