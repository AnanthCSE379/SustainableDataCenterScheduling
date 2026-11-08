"""Explicit CLI entry point; never start training just by importing this file.

Ordinary arguments delegate to src.train. --background starts a detached worker
with one run directory, a pid.json identity record and an append-only training.log.
This launcher does not automatically resume a paused worker or install caffeinate.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    """Validate a requested foreground/background launch and reject duplicate PIDs."""
    if "--background" not in sys.argv:
        from src.train import main as run

        return run()

    # MISCELLANEOUS: launch a background worker and record its process ID.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", default="may-vc-v4")
    args = parser.parse_args()
    if (
        not args.run_id
        or Path(args.run_id).name != args.run_id
        or args.run_id in (".", "..")
    ):
        parser.error("run ID must be a single folder name")
    folder = ROOT / "results" / args.run_id
    folder.mkdir(parents=True, exist_ok=True)
    pidfile = folder / "pid.json"
    if pidfile.exists():
        # Signal zero checks liveness only; it does not resume, stop or kill a worker.
        pid = json.loads(pidfile.read_text())["pid"]
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            raise SystemExit("Cannot verify the old worker; no duplicate was started.")
        else:
            raise SystemExit(f"Worker {pid} is still alive; no duplicate was started.")

    env = os.environ.copy()
    # Bound this child process's numerical-library thread pools; the experiment
    # later profiles its PyTorch settings. Do not alter the parent environment.
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    command = [sys.executable, "-B", "-m", "src.train", "--run-id", args.run_id]
    if args.resume:
        command.append("--resume")
    with (folder / "training.log").open("a") as log:
        # A new process session lets the requested run survive closing the terminal.
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pidfile.write_text(
        json.dumps(
            dict(pid=process.pid, python=sys.executable, run_id=args.run_id), indent=2
        )
        + "\n"
    )
    print(f"Background worker {process.pid}. Results: {folder}")


if __name__ == "__main__":
    main()
