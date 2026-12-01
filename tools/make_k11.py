"""Build the push directory of the K11 zoo notebook: src/K11_Feature_Lab_Model_Zoo.py with src/zoo_lib.py inlined (the
notebook must be self-contained on Kaggle) and an optional baked config, plus kernel-metadata.json (private).

Usage: python tools/make_k11.py [<slug-suffix> '<json overrides>'] [--cpu] [--sources owner/slug ...]
  python tools/make_k11.py                                  -> kaggle/push_k11_zoo/         (GPU T4 x2)
  python tools/make_k11.py gbm '{"ONLY": ["glm", "gb_"]}' --cpu -> kaggle/push_k11_gbm/     (CPU only)
"""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LM_SOURCES = ["mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8"]      # own GPT-2 target-first run (5 folds), read by the stack cell


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cpu = "--cpu" in sys.argv
    sources = LM_SOURCES
    if "--sources" in sys.argv:
        i = sys.argv.index("--sources")
        sources = [a for a in sys.argv[i + 1:] if not a.startswith("--")]
        args = [a for a in args if a not in sources]
    suffix = args[0] if args else "zoo"
    overrides = json.loads(args[1]) if len(args) > 1 else {}
    d = os.path.join(ROOT, "kaggle", f"push_k11_{suffix}")
    os.makedirs(d, exist_ok=True)
    src = open(os.path.join(ROOT, "src", "K11_Feature_Lab_Model_Zoo.py")).read()
    lib = open(os.path.join(ROOT, "src", "zoo_lib.py")).read()
    marker = "# @@ZOO_LIB@@ (tools/make_k11.py pastes src/zoo_lib.py here)\nfrom zoo_lib import *  # noqa: F401,F403\n"
    assert src.count(marker) == 1, "zoo_lib marker not found"
    src = src.replace(marker, lib.rstrip() + "\n")
    hook = 'if os.environ.get("K11_CFG"):\n    CFG.update(json.loads(os.environ["K11_CFG"]))\n'
    assert src.count(hook) == 1
    if overrides:
        src = src.replace(hook, hook + f"CFG.update({json.dumps(overrides)})  # baked variant: {suffix}\n")
    slug = "s6e11-k11-feature-lab-model-zoo" if suffix == "zoo" else f"s6e11-k11-{suffix}"
    title = "S6E11 K11 Feature Lab Model Zoo" if suffix == "zoo" else slug
    tmp = os.path.join(d, "_src.py")
    open(tmp, "w").write(src)
    nb = f"{slug}.ipynb"
    subprocess.run([os.path.join(ROOT, ".venv", "bin", "python"), os.path.join(ROOT, "tools", "py2nb.py"), tmp, os.path.join(d, nb)], check=True)
    os.remove(tmp)
    meta = {"id": f"mojjeed/{slug}", "title": title, "code_file": nb, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": not cpu, "enable_tpu": False, "enable_internet": True,
            "competition_sources": ["playground-series-s6e11"],
            "dataset_sources": ["uditjain13/credit-card-fraud-detection-2026"], "kernel_sources": sources, "model_sources": []}
    if not cpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print(d, meta["id"], "CPU" if cpu else "GPU T4 x2")


if __name__ == "__main__":
    main()
