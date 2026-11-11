#!/usr/bin/env python3
"""Paired comparison of two experiment presets over shared seeds.

Each run leaves two files in the run directory: `<preset>_s<N>.log` (console output, where the
held-out `EVAL step=... held_out_loss=...` lines live) and `<preset>_s<N>.jsonl` (one metrics
row per logged step). Curves come from the .log, speed and pacing from the .jsonl.

The comparison is paired: the same `--seed` gives the same weight init and the same batch
order, so the per-seed difference is what the mechanism did and the scatter between seeds is
what the seed alone did. A run counts only when its log ends with the completion line: a
killed run's curve stops early, and comparing it against a finished one turns a machine
hiccup into an apparent regression.

With a single seed there is no error bar. The report prints that sentence instead of a nan.

Usage:
    experiments/report.py base depthmix
    experiments/report.py depthmix --base base --seeds 1,2,3 --dir experiments/runs
"""
import argparse
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

COMPLETION = "Training Loop Successfully Completed"
EVAL_RE = re.compile(r"EVAL step=(\d+) held_out_loss=(-?(?:\d+(?:\.\d+)?|inf|nan))")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def discover(directory: Path, preset: str, prefix: str = "") -> dict:
    """seed -> log path for every log of this preset in the directory."""
    pattern = re.compile(re.escape(prefix + preset) + r"_s(\d+)\.log$")
    out = {}
    for path in sorted(directory.glob(f"{prefix}{preset}_s*.log")):
        match = pattern.match(path.name)
        if match:
            out[int(match.group(1))] = path
    return out


def finished(log_path: Path) -> bool:
    lines = [line for line in read_text(log_path).splitlines() if line.strip()]
    return any(COMPLETION in line for line in lines[-5:])


def curve(log_path: Path) -> dict:
    """step -> held-out loss. A duplicated step keeps the last line, i.e. the newest run.
    A diverged run writes inf or nan there; those points are not a curve."""
    out = {}
    for step, loss in EVAL_RE.findall(read_text(log_path)):
        value = float(loss)
        if math.isfinite(value):
            out[int(step)] = value
    return out


def metrics(jsonl_path: Path) -> list:
    """Metrics rows sorted by step, one per step, tolerant of a half-written last line."""
    by_step = {}
    if not jsonl_path.exists():
        return []
    for line in read_text(jsonl_path).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            by_step[row["step"]] = row
    return [by_step[step] for step in sorted(by_step)]


def numbers(rows, key):
    return [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]


def speed(rows) -> dict:
    """Median and mean tokens/s. The first logged row carries the startup micro-profile and
    runs several times slower than the steady state, so it is dropped when there is enough
    of a run to have a steady state."""
    steady = rows[1:] if len(rows) > 3 else rows
    tps = [value for value in numbers(steady, "tokens_per_second") if value > 0]
    if not tps:
        return {}
    wall = numbers(rows, "elapsed_seconds")
    return {
        "median": st.median(tps),
        "mean": st.mean(tps),
        "rows": len(tps),
        "wall_s": wall[-1] if wall else None,
    }


def pacing(rows) -> dict:
    """Duty cycle from the optional paused_ms / busy_ms fields.

    Those fields may be written per logged period or as a running total; a monotonically
    increasing sequence is read as the total, anything else is summed.
    """
    paused = numbers(rows, "paused_ms")
    if not paused:
        return {}
    busy = numbers(rows, "busy_ms")
    cumulative = (
        len(paused) > 2
        and all(later >= earlier for earlier, later in zip(paused, paused[1:]))
        and paused[-1] > paused[0]
    )
    total_paused = paused[-1] if cumulative else sum(paused)
    wall = numbers(rows, "elapsed_seconds")
    wall_ms = wall[-1] * 1000.0 if wall else None
    if busy:
        total_busy = busy[-1] if cumulative else sum(busy)
    elif wall_ms is not None:
        total_busy = wall_ms - total_paused
    else:
        total_busy = None
    duty = None
    if total_busy is not None and total_busy + total_paused > 0:
        duty = 100.0 * total_busy / (total_busy + total_paused)
    return {"paused_ms": total_paused, "duty": duty, "wall_ms": wall_ms, "cumulative": cumulative}


def relative(diff: float, reference: float) -> str:
    if reference == 0:
        return "     n/a"
    return f"{100.0 * diff / reference:+.2f}%"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired comparison of two presets over shared seeds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("presets", nargs="+", metavar="PRESET",
                        help="VARIANT, or BASE VARIANT")
    parser.add_argument("--base", default=None, help="base preset (default: base)")
    parser.add_argument("--variant", default=None, help="variant preset, when positional is ambiguous")
    parser.add_argument("--seeds", default=None,
                        help="comma or space separated seed numbers (default: every seed on disk)")
    parser.add_argument("--dir", default=None, help="run directory (default: experiments/runs)")
    parser.add_argument("--prefix", default="",
                        help="file name prefix before the preset, e.g. 'ab_' for old bundles")
    args = parser.parse_args()

    directory = Path(args.dir) if args.dir else Path(__file__).resolve().parent / "runs"
    if not directory.is_dir():
        print(f"no run directory {directory} yet — run ./experiments/run.sh <preset> first")
        return 0

    if args.variant:
        base_name, variant_name = args.base or "base", args.variant
    elif len(args.presets) == 1:
        base_name, variant_name = args.base or "base", args.presets[0]
    elif len(args.presets) == 2:
        base_name, variant_name = (args.base or args.presets[0]), args.presets[1]
    else:
        print("report.py: give one variant preset, or base and variant", file=sys.stderr)
        return 2
    if base_name == variant_name:
        print("report.py: base and variant are the same preset", file=sys.stderr)
        return 2

    base_logs = discover(directory, base_name, args.prefix)
    var_logs = discover(directory, variant_name, args.prefix)
    presets = Path(__file__).resolve().parent

    def hint(name: str) -> str:
        script = presets / f"{name}.sh"
        return f"./experiments/{name}.sh" if script.exists() else "experiments/run.sh <preset>"

    if not base_logs:
        print(f"no {base_name} runs in {directory}; run {hint(base_name)} first")
        return 0
    if not var_logs:
        print(f"no {variant_name} runs in {directory}; run {hint(variant_name)} first")
        return 0

    if args.seeds:
        wanted = sorted({int(part) for part in re.split(r"[,\s]+", args.seeds.strip()) if part})
    else:
        wanted = sorted(set(base_logs) & set(var_logs))
    if not wanted:
        print(f"no seed is present for both {base_name} and {variant_name} in {directory}")
        return 0

    curves = {}
    notes = []
    for name, logs in ((base_name, base_logs), (variant_name, var_logs)):
        for seed in wanted:
            path = logs.get(seed)
            if path is None:
                notes.append(f"{name} seed {seed}: no log")
                continue
            points = curve(path)
            if not points:
                notes.append(f"{name} seed {seed}: no EVAL lines in {path.name} (was --eval-every set?)")
                continue
            if not finished(path):
                notes.append(
                    f"{name} seed {seed}: no completion line, curve stops at step {max(points)}, "
                    "left out of the pairing"
                )
                continue
            curves[(name, seed)] = points

    steps = sorted({step for (name, _), points in curves.items() if name == base_name for step in points})
    if not steps:
        print(f"no completed held-out curve for {base_name}; nothing to compare")
        for note in notes:
            print(f"  ! {note}")
        return 0

    per_step = {}
    for step in steps:
        pairs = []
        for seed in wanted:
            base_point = curves.get((base_name, seed), {}).get(step)
            var_point = curves.get((variant_name, seed), {}).get(step)
            if base_point is None or var_point is None:
                continue
            pairs.append((seed, var_point - base_point, base_point, var_point))
        if pairs:
            diffs = [diff for _, diff, _, _ in pairs]
            base_mean = st.mean([base_point for _, _, base_point, _ in pairs])
            per_step[step] = {"pairs": pairs, "diffs": diffs, "base_mean": base_mean}

    common = sorted(per_step)
    if not common:
        print(f"{base_name} and {variant_name} never evaluated at the same step; nothing paired")
        for note in notes:
            print(f"  ! {note}")
        return 0

    print(f"PAIRED DIFFERENCE ({variant_name} - {base_name}), nats of held-out cross-entropy")
    print(f"negative is better for {variant_name}. runs: {directory}")
    print(f"seeds compared: {', '.join(str(seed) for seed in wanted)}")
    for note in notes:
        print(f"  ! {note}")
    print()

    header = f"{'step':>6}  " + "".join(f"{'s' + str(seed):>10}  " for seed in wanted) \
             + f"{'mean':>10}  {'rel%':>8}  {'scatter':>9}  {'se':>9}"
    print(header)
    print("-" * len(header))
    for step in common:
        entry = per_step[step]
        cells = {seed: diff for seed, diff, _, _ in entry["pairs"]}
        row = f"{step:>6}  " + "".join(
            f"{cells[seed]:+10.4f}  " if seed in cells else f"{'--':>10}  " for seed in wanted
        )
        mean = st.mean(entry["diffs"])
        n = len(entry["diffs"])
        row += f"{mean:>10.4f}  {relative(mean, entry['base_mean']):>8}  "
        if n >= 2:
            scatter = st.stdev(entry["diffs"])
            row += f"{scatter:>9.4f}  {scatter / n ** 0.5:>9.4f}"
        else:
            row += f"{'n/a':>9}  {'n/a':>9}"
        print(row)

    if max(len(per_step[step]["diffs"]) for step in common) < 2:
        print("\nsingle seed: no error bar (scatter and standard error need two seeds or more)")

    print()
    last = common[-1]
    entry = per_step[last]
    diffs = entry["diffs"]
    n = len(diffs)
    mean = st.mean(diffs)
    var_mean = st.mean([var_point for _, _, _, var_point in entry["pairs"]])
    print(f"final step {last}: {base_name} {entry['base_mean']:.4f} | "
          f"{variant_name} {var_mean:.4f}")
    print(f"  mean paired diff {mean:+.4f} nats ({relative(mean, entry['base_mean']).strip()} of {base_name})")
    if n >= 2:
        scatter = st.stdev(diffs)
        se = scatter / n ** 0.5
        band = 2.0 * se
        print(f"  scatter between seeds {scatter:.4f}, standard error {se:.4f}")
        if mean != 0.0:
            agree = sum(1 for diff in diffs if diff < 0)
            print(f"  seeds agreeing with the sign of the mean: {max(agree, n - agree)}/{n}")
        if se == 0.0:
            # Identical diffs: either the runs are deterministic and identical, or the seeds
            # never actually differed. Either way there is no error bar to compare against.
            verdict = (f"{variant_name} ahead on every seed" if mean < 0 else
                       f"{base_name} ahead on every seed" if mean > 0 else
                       "no difference on any seed")
            print(f"  verdict: {verdict} (zero scatter, the 2-sigma band collapses)")
        elif mean < -band:
            print(f"  verdict: {variant_name} ahead beyond 2 sigma (+-{band:.4f})")
        elif mean > band:
            print(f"  verdict: {base_name} ahead beyond 2 sigma (+-{band:.4f})")
        else:
            print(f"  verdict: inside the noise band (+-{band:.4f})")
    else:
        print("  single seed: no error bar")

    if len(common) > 1:
        first = common[0]
        first_mean = st.mean(per_step[first]["diffs"])
        if abs(mean - first_mean) < 1e-9:
            trend = f"held at {mean:+.4f} from step {first} to step {last}"
        elif abs(mean) > abs(first_mean):
            trend = f"widened from {first_mean:+.4f} at step {first} to {mean:+.4f} at step {last}"
        else:
            trend = f"shrunk from {first_mean:+.4f} at step {first} to {mean:+.4f} at step {last}"
        print(f"  the gap {trend}")

    print()
    print("THROUGHPUT (tokens/s over logged steps, first row dropped as startup)")
    rows = {(name, seed): metrics(directory / f"{args.prefix}{name}_s{seed}.jsonl")
            for name in (base_name, variant_name) for seed in wanted}
    base_speed = [speed(rows[(base_name, seed)]) for seed in wanted if rows[(base_name, seed)]]
    base_median = st.median([entry["median"] for entry in base_speed]) if base_speed else 0.0
    for name in (base_name, variant_name):
        summaries = [speed(rows[(name, seed)]) for seed in wanted if rows[(name, seed)]]
        summaries = [summary for summary in summaries if summary]
        if not summaries:
            print(f"  {name:<10} no metrics rows")
            continue
        median = st.median([summary["median"] for summary in summaries])
        mean_speed = st.median([summary["mean"] for summary in summaries])
        line = f"  {name:<10} {median:8.0f} tok/s median  {mean_speed:8.0f} mean"
        if base_median > 0 and name != base_name:
            line += f"  ({100.0 * (median / base_median - 1.0):+.1f}% vs {base_name})"
        print(line)

    print()
    print("PACING (from paused_ms / busy_ms when the metrics carry them)")
    saw_pacing = False
    for name in (base_name, variant_name):
        info = [pacing(rows[(name, seed)]) for seed in wanted if rows[(name, seed)]]
        info = [entry for entry in info if entry]
        if not info:
            continue
        saw_pacing = True
        duty = st.median([entry["duty"] for entry in info if entry["duty"] is not None] or [0.0])
        paused = st.median([entry["paused_ms"] for entry in info])
        line = f"  {name:<10} duty {duty:5.1f}%  paused {paused / 1000.0:8.1f} s total"
        wall = [entry["wall_ms"] for entry in info if entry["wall_ms"]]
        if wall and paused > 0:
            line += f"  ({100.0 * paused / st.median(wall):.1f}% of wall clock)"
        print(line)
    if not saw_pacing:
        print("  no paused_ms in the metrics; the binary predates the pacing telemetry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
