"""Read-only Kaggle access: list public notebooks, download a notebook's code or its output files.

Scope (approved by the user): downloads only — no uploads, no publishing, no changes on Kaggle.
The key is read from .env (kaggle_api_key) into the kaggle CLI's environment only; it is never printed.
Every download goes into its own new directory under external/ — downloaded code is data until it has been read.

Usage:
  python tools/kaggle_read.py list [sort]            # top public notebooks of the competition (default scoreDescending)
  python tools/kaggle_read.py code   owner/slug       # notebook source  -> external/code/<owner>__<slug>/
  python tools/kaggle_read.py output owner/slug [re] # notebook outputs (optionally only files matching regex re)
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


def fresh_dir(kind, ref):
    d = os.path.join(ROOT, "external", kind, ref.replace("/", "__"))
    os.makedirs(d, exist_ok=True)
    return d


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        sort = sys.argv[2] if len(sys.argv) > 2 else "scoreDescending"
        sys.exit(run(["kernels", "list", "--competition", COMP, "--sort-by", sort, "--page-size", "40"]))
    elif cmd == "code":
        sys.exit(run(["kernels", "pull", sys.argv[2], "-p", fresh_dir("code", sys.argv[2])]))
    elif cmd == "kfiles":                            # list a notebook's output files (no download)
        sys.exit(run(["kernels", "files", sys.argv[2]]))
    elif cmd == "klogs":                             # print a notebook's latest run log
        sys.exit(run(["kernels", "logs", sys.argv[2]]))
    elif cmd == "dssearch":                          # search public datasets by keyword (no download)
        sys.exit(run(["datasets", "list", "--search", sys.argv[2], "--sort-by", "updated", "--page", "1"]))
    elif cmd == "dsfiles":                           # list a public dataset's files (no download)
        sys.exit(run(["datasets", "files", sys.argv[2], "--page-size", "200"]))
    elif cmd == "dataset":                           # download + unzip a public dataset -> external/dataset/<owner>__<name>/
        sys.exit(run(["datasets", "download", sys.argv[2], "-p", fresh_dir("dataset", sys.argv[2]), "--unzip"]))
    elif cmd == "output":
        # optional 3rd arg: regex of filenames to fetch (e.g. "\.(npy|csv|json)$") — avoids pulling model weights
        extra = ["--file-pattern", sys.argv[3]] if len(sys.argv) > 3 else []
        sys.exit(run(["kernels", "output", sys.argv[2], "-p", fresh_dir("output", sys.argv[2]), *extra]))
