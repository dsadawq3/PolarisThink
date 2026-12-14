#!/usr/bin/env bash
# Serial slot for every device-touching command on this repo.
#
# The binary itself refuses to start when another PolarisThink holds the GPU lock, so concurrent
# agents must queue here instead of racing: the slot is a mkdir, released on exit/interrupt.
#
# usage: tools/gpu-run.sh <label> <command...>
#   log  -> bench/<label>.log   (full output)
#   tail -> last 30 lines on stdout
set -u
label=${1:?usage: tools/gpu-run.sh <label> <command...>}
shift
root=$(cd "$(dirname "$0")/.." && pwd)
lockdir="${TMPDIR:-/tmp}/polaris-gpu-run.lock"
mkdir -p "$root/bench"
log="$root/bench/${label}.log"
acquired=0
for _ in $(seq 1 720); do
  if mkdir "$lockdir" 2>/dev/null; then acquired=1; break; fi
  # A Ctrl-Break sent to the trainer kills this shell before its EXIT trap can run, so a dead
  # holder's slot must be reclaimable: if the pid in the holder file is gone, the slot is stale.
  if [ -f "$lockdir/holder" ]; then
    holder_pid=
    read -r holder_pid _ < "$lockdir/holder" 2>/dev/null || holder_pid=
    if [ -n "${holder_pid:-}" ] && ! kill -0 "$holder_pid" 2>/dev/null; then
      echo "gpu-run: reclaiming stale slot lock of dead pid $holder_pid" >&2
      rm -rf "$lockdir"
      continue
    fi
  fi
  sleep 5
done
if [ "$acquired" -ne 1 ]; then
  echo "gpu-run: slot lock timeout after 1h; not running $label" >&2
  exit 75
fi
echo "$$ $label" > "$lockdir/holder"
cleanup() { rm -rf "$lockdir"; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cd "$root" || exit 1
"$@" >"$log" 2>&1
code=$?
echo "gpu-run: label=$label exit=$code log=$log"
tail -n 30 "$log"
exit "$code"
