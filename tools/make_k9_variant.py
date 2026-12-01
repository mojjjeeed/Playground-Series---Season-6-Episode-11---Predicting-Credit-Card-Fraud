"""Build a push directory for a K9 GPT-2 TPU variant: the notebook of src/K9_GPT2_Storyteller_TPU.py with a baked
config override, plus kernel-metadata.json (private, TPU v5e-8, internet on).

Usage: python tools/make_k9_variant.py <slug-suffix> '<json overrides>' [kernel_source ...]
  e.g. python tools/make_k9_variant.py tf-f1234 '{"FOLDS": [1,2,3,4], "REPLICA": "input"}' mojjeed/s6e11-k9-gpt-2-storyteller-tpu
Writes kaggle/push_k9_<suffix>/ ; the kernel slug is s6e11-k9-<suffix>.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    suffix, overrides = sys.argv[1], json.loads(sys.argv[2])
    sources = sys.argv[3:]
    d = os.path.join(ROOT, "kaggle", f"push_k9_{suffix}")
    os.makedirs(d, exist_ok=True)
    src = open(os.path.join(ROOT, "src", "K9_GPT2_Storyteller_TPU.py")).read()
    hook = 'if os.environ.get("K9_CFG"):\n    CFG.update(json.loads(os.environ["K9_CFG"]))\n'
    assert src.count(hook) == 1
    src = src.replace(hook, hook + f"CFG.update({json.dumps(overrides)})  # baked variant: {suffix}\n")
    tmp = os.path.join(d, "_src.py")
    open(tmp, "w").write(src)
    nb = f"s6e11-k9-{suffix}.ipynb"
    subprocess.run([os.path.join(ROOT, ".venv", "bin", "python"), os.path.join(ROOT, "tools", "py2nb.py"), tmp,
                    os.path.join(d, nb)], check=True)
    os.remove(tmp)
    meta = {"id": f"mojjeed/s6e11-k9-{suffix}", "title": f"s6e11-k9-{suffix}", "code_file": nb, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": True,
            "machine_shape": "TpuV5E8", "enable_internet": True, "competition_sources": ["playground-series-s6e11"],
            "dataset_sources": ["uditjain13/credit-card-fraud-detection-2026"], "kernel_sources": sources,
            "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print(d, meta["id"])


if __name__ == "__main__":
    main()
