"""CLI entry point for EDRL training (delegates to src.train).

Examples:
    python3 train.py --day 2021-06-16 --iterations 800
    python3 train.py --day 2021-06-16 --smoke
    python3 train.py --background --run-id case_june16 --day 2021-06-16
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    if "--background" not in sys.argv:
        from src.train import main as run

        return run()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--run-id", default="edrl-run")
    args, remainder = parser.parse_known_args()

    folder = ROOT / "results" / args.run_id
    folder.mkdir(parents=True, exist_ok=True)
    pidfile = folder / "pid.json"
    if pidfile.exists():
        pid = json.loads(pidfile.read_text())["pid"]
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise SystemExit(f"Worker {pid} is still alive; refusing duplicate launch.")

    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    cmd = [sys.executable, "-B", "-m", "src.train", "--run-id", args.run_id, *remainder]
    with (folder / "training.log").open("a") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pidfile.write_text(
        json.dumps(dict(pid=proc.pid, python=sys.executable, run_id=args.run_id), indent=2) + "\n"
    )
    print(f"Started background worker PID {proc.pid}. Logs: {folder / 'training.log'}")


if __name__ == "__main__":
    main()
