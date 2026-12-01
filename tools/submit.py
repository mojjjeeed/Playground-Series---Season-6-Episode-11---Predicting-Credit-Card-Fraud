"""Submit a CSV to the competition and/or list our own submission scores.

The Kaggle key is read from .env (kaggle_api_key) into the environment of the kaggle CLI only; never printed.
Scope (per the user): submissions only — no dataset/kernel/discussion access.

Usage:
  python tools/submit.py submit submissions/lgbm_d3.csv "message"
  python tools/submit.py scores
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMP = "playground-series-s6e11"
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")


def env_with_key():
    env = dict(os.environ)
    for line in open(os.path.join(ROOT, ".env")):
        k, _, v = line.strip().partition("=")
        if k.lower() == "kaggle_api_key":
            env["KAGGLE_API_TOKEN"] = v.strip().strip('"').strip("'")
    return env


def run(args):
    r = subprocess.run([KAGGLE, *args], env=env_with_key(), capture_output=True, text=True)
    print((r.stdout + r.stderr).strip())
    return r.returncode


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        sys.exit(run(["competitions", "submit", COMP, "-f", sys.argv[2], "-m", sys.argv[3]]))
    elif cmd == "scores":
        sys.exit(run(["competitions", "submissions", COMP]))
