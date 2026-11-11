"""Legacy entry point for the depth-mixing A/B kept in the repository root.

The real tool is `experiments/report.py`: presets, seeds, run directories, error bars that stay
honest with one seed. Old bundles kept their runs in the root as `ab_<arm>_s<N>.{log,jsonl}`
with the arms `base` and `mix`, so this wrapper calls the same code with the root as its run
directory and those two arm names. Without arguments it reads exactly what ab_report.py always
read. Anything else on the command line is passed through, so `--seeds 1,2` still works.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "experiments" / "report.py"

if not REPORT.exists():
    sys.exit(f"ab_report.py: {REPORT} is missing; the paired report lives there now")

raise SystemExit(
    subprocess.call(
        [sys.executable, str(REPORT), "base", "mix", "--dir", str(ROOT), "--prefix", "ab_"]
        + sys.argv[1:]
    )
)
