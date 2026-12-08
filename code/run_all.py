"""
Run the complete pipeline: every algorithm separately (each script writes its own
tables and figures), then the cross-method comparison, Figure 2 and Figure 8.

    python run_all.py                 # full experiment (5 seeds, all experiments)
    python run_all.py --quick         # smoke test of the whole pipeline
    python run_all.py --only tsgan asen compare_all
Any other flag (--data-dir, --results-dir, --seeds, --epochs) is passed on to every script.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ORDER = ["spatial_split_map", "rf", "svm", "vanilla_transformer", "gat_only", "densenet_meta", "asen",
         "tsgan", "compare_all", "classification_maps"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--only", nargs="*", default=ORDER, choices=ORDER)
args, passthrough = ap.parse_known_args()
here = Path(__file__).resolve().parent
failed = []
for name in [n for n in ORDER if n in args.only]:
    cmd = [sys.executable, str(here / f"{name}.py")] + passthrough
    print(f"\n{'=' * 70}\n>>> {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=here)
    print(f"<<< {name}: {'OK' if r.returncode == 0 else 'FAILED'} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if r.returncode != 0:
        failed.append(name)
print("\nAll scripts finished." if not failed else f"\nFailed: {failed}")
sys.exit(1 if failed else 0)
