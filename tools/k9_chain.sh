#!/bin/bash
# Run K9 TPU kernels one after another (Kaggle allows one TPU session at a time):
# wait for the running kernel, download its outputs, push the next push dir.
# Usage: tools/k9_chain.sh <running-slug> <push-dir> [<push-dir> ...]
P=/Users/majjjeeeeeed/Documents/playground-series-s6e11
cd $P
PY=$P/.venv/bin/python
wait_done() {
  while true; do
    s=$($PY tools/kaggle_push.py status $1 2>&1)
    case "$s" in
      *COMPLETE*) echo "$(date +%H:%M) $1 COMPLETE"; return 0;;
      *ERROR*|*CANCEL*|*FAIL*) echo "$(date +%H:%M) $1 FAILED: $s"; return 1;;
    esac
    sleep 120
  done
}
fetch() {
  $PY tools/kaggle_read.py output $1 '\.(npy|json|log|txt)$' > /dev/null 2>&1
  echo "$(date +%H:%M) downloaded outputs of $1: $(ls external/output/${1/\//__}/parts 2>/dev/null | wc -l | tr -d ' ') part files"
  f=external/output/${1/\//__}/k9_summary.json
  [ -f $f ] && $PY -c "import json;s=json.load(open('$f'));print({k:{kk:vv for kk,vv in v.items() if kk in ('auc_mean_llr','auc_lse','auc_last','auc_sum_fields','minutes')} for k,v in s['folds'].items()})"
}
cur=$1; shift
wait_done $cur || exit 1
fetch $cur
for d in "$@"; do
  slug=$($PY -c "import json;print(json.load(open('$d/kernel-metadata.json'))['id'])")
  for try in 1 2 3 4 5 6; do
    out=$($PY tools/kaggle_push.py push $d 2>&1 | tail -2)
    echo "$out" | grep -q "successfully pushed" && break
    echo "$(date +%H:%M) push $slug retry $try: $out"; sleep 300
  done
  echo "$(date +%H:%M) pushed $slug"
  sleep 60
  wait_done $slug || exit 1
  fetch $slug
done
echo "$(date +%H:%M) CHAIN DONE"
