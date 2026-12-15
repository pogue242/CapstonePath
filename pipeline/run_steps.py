# runs the steps of a model in order, one process per step; GPU steps can use another Python (the GPU env)
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(steps, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-python", default=sys.executable, help="python of the GPU env, for the photo model steps")
    ap.add_argument("--start", type=int, default=0, help="first step to run (steps are numbered from 0)")
    ap.add_argument("--list", action="store_true", help="print the steps and stop")
    a = ap.parse_args(argv)
    for i, (kind, script, args, env) in enumerate(steps):
        line = f"[{i}] {kind} {script} {' '.join(args)}"
        if a.list or i < a.start:
            print(line if a.list else f"{line} (skipped)")
            continue
        print(line, flush=True)
        py = a.gpu_python if kind == "gpu" else sys.executable
        subprocess.run([py, str(ROOT / script), *args], cwd=ROOT, env={**os.environ, **env}, check=True)
