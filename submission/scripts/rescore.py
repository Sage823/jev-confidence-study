"""Refresh aggregate tables from complete fixed runs and sampling output. No inference."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PYTHONPATH=str(root / "src"))
snapshots = Path("experiments/large/final")


def run(script, *args, stdout=None):
    print("Running", script, flush=True)
    subprocess.run([sys.executable, script, *args], check=True, env=env, cwd=root, stdout=stdout)


if __name__ == "__main__":
    run("scripts/freeze.py")
    run("scripts/snapshot20.py")
    run("analysis/review.py", "--refit")
    run("analysis/agreement.py")
    run("analysis/export.py", "--snapshots", snapshots)
    for step in ("matched_large", "intervals20", "sensitivity20"):
        run("scripts/" + step + ".py", snapshots)
    for name in ("matched", "intervals", "sensitivity"):
        src = root / snapshots / (name + ".csv")
        (root / "aggregates" / src.name).write_bytes(src.read_bytes())
    usage = root / "aggregates/vllm.csv"
    tmp = usage.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as out:
        run("scripts/sampling_usage.py", stdout=out)
    tmp.replace(usage)
    run("reproduce.py", "--new-run")
