"""Run the whole pipeline end to end (download -> audit -> split -> train -> evaluate).

    python scripts/run_all.py                 # everything
    python scripts/run_all.py --skip-cnn      # classical models only (fast)
    python scripts/run_all.py --from evaluate # resume from a step

Each step is a separate process, so a failure stops the run with a clear message.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = [
    ("download", [PY, "scripts/download_datasets.py"]),
    ("manifest", [PY, "scripts/build_manifest.py"]),
    ("audit", [PY, "scripts/audit_datasets.py"]),
    ("split", [PY, "-m", "ml.split"]),
    ("classical", [PY, "-m", "ml.train_classical"]),
    ("cnn", [PY, "-m", "ml.train_cnn"]),
    ("evaluate", [PY, "-m", "ml.evaluate"]),
    ("experiments", [PY, "-m", "ml.experiments"]),
    ("results-doc", [PY, "scripts/write_results_doc.py"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STEPS], default="download")
    args = ap.parse_args()
    names = [s for s, _ in STEPS]
    for name, cmd in STEPS[names.index(args.start) :]:
        if name == "cnn" and args.skip_cnn:
            print("== cnn: skipped (--skip-cnn); CNN models will show as NOT TRAINED")
            continue
        print(f"== {name}: {' '.join(cmd[1:])}", flush=True)
        t = time.perf_counter()
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            sys.exit(f"step '{name}' failed; fix the error above and resume with --from {name}")
        print(f"== {name}: done in {time.perf_counter() - t:.0f}s", flush=True)
