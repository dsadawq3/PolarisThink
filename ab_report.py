"""Paired report for the depth-mixing A/B.

Reads ab_<arm>_s<seed>.log / .jsonl for the two arms, joins the held-out curves on the
evaluation step, and reports the paired difference. A paired difference is what the
experiment is for: both arms of a seed saw the same init and the same batch order, so the
difference has far less variance than either curve alone.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("base", "mix")
SEEDS = sorted(
    int(m.group(1))
    for p in ROOT.glob("ab_base_s*.log")
    for m in [re.match(r"ab_base_s(\d+)\.log$", p.name)]
    if m
) or [1]
EVAL_RE = re.compile(r"EVAL step=(\d+) held_out_loss=([\d.]+)")


def load_curve(arm, seed):
    log = ROOT / f"ab_{arm}_s{seed}.log"
    if not log.exists():
        return {}
    text = log.read_text(encoding="utf-8", errors="replace")
    return {int(s): float(v) for s, v in EVAL_RE.findall(text)}


def load_speed(arm, seed):
    path = ROOT / f"ab_{arm}_s{seed}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        tps = row.get("tokens_per_second")
        if isinstance(tps, (int, float)) and tps > 0:
            out.append(float(tps))
    return out


curves = {(a, s): load_curve(a, s) for a in ARMS for s in SEEDS}
steps = sorted({step for (a, _), c in curves.items() if a == "base" for step in c})
if not steps:
    print("no eval steps yet — run ./run_ab.sh first")
    sys.exit(0)

print("PAIRED DIFFERENCE (mix - base), nats of held-out cross-entropy\n")
header = "step    " + "".join(f"seed{s:<2}   " for s in SEEDS) + "mean_diff   rel%    "
print(header)
print("-" * len(header))

final = {}
for step in steps:
    diffs = []
    for s in SEEDS:
        b = curves[("base", s)].get(step)
        m = curves[("mix", s)].get(step)
        if b is None or m is None:
            continue
        diffs.append(m - b)
    if not diffs:
        continue
    mean = st.mean(diffs)
    base_mean = st.mean([curves[("base", s)][step] for s in SEEDS if step in curves[("base", s)]])
    cells = "".join(
        f"{curves[('mix', s)][step] - curves[('base', s)][step]:+.4f}   "
        if step in curves[("mix", s)] and step in curves[("base", s)]
        else "   --     "
        for s in SEEDS
    )
    print(f"{step:<7d} {cells}{mean:+.4f}   {100 * mean / base_mean:+.2f}%")
    final[step] = (diffs, mean, base_mean)

print()
last = steps[-1]
diffs, mean, base_mean = final[last]
se = st.stdev(diffs) / (len(diffs) ** 0.5) if len(diffs) > 1 else float("nan")
print(f"final step {last}: base {base_mean:.4f}, mix {base_mean + mean:.4f}")
print(f"  mean paired diff {mean:+.4f} nats ({100 * mean / base_mean:+.2f}%)")
print(f"  scatter between seeds {st.stdev(diffs):.4f}, standard error {se:.4f}")
print(f"  verdict: {'mix ahead' if mean < -2 * abs(se) else 'base ahead' if mean > 2 * abs(se) else 'inside noise'}"
      f" (2-sigma band +-{2 * abs(se):.4f})")

print("\nTHROUGHPUT (mean tokens/s over logged steps)")
base_speed = [v for s in SEEDS for v in load_speed("base", s)]
base_mean_speed = st.mean(base_speed) if base_speed else 0.0
for a in ARMS:
    vals = [v for s in SEEDS for v in load_speed(a, s)]
    if not vals or base_mean_speed == 0:
        continue
    mean_speed = st.mean(vals)
    delta_pct = 100.0 * (mean_speed / base_mean_speed - 1.0)
    print(f"  {a:<5} {mean_speed:8.0f} tok/s   ({delta_pct:+.1f}% vs base)")
