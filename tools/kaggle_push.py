"""Push a notebook directory (notebook + kernel-metadata.json) to Kaggle, and check a pushed kernel's status.

Uploading is OUTSIDE the key's default scope (submissions + read-only downloads): use this only for a notebook the
user has explicitly approved for upload. The key is read from .env into the CLI's environment only, never printed.

Usage:
  python tools/kaggle_push.py push   <dir>          # dir holds the .ipynb and kernel-metadata.json
  python tools/kaggle_push.py status <owner/slug>
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
    if cmd == "push":
        sys.exit(run(["kernels", "push", "-p", sys.argv[2]]))
    elif cmd == "status":
        sys.exit(run(["kernels", "status", sys.argv[2]]))
