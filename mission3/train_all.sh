#!/bin/bash
# Re-train the ensemble members with the original recipes.
#   bash train_all.sh                  # team_sam (seed 0, 44) then Qwen
#   bash train_all.sh team_sam         # only one group: team_sam | qwen
# GPU: set CUDA_VISIBLE_DEVICES before running (one GPU is used at a time). Data: ./data/{train,valid|test}.
# New weights go to work/team_sam/weights/team_sam/ and work/qwen3_4b_1024_tw_raw/weights/ (weights/ is not touched).
#
# team_sam: frame -> TAPT (vendor/m3_tapt.py) -> seed 0 (team_sam_train/train.ipynb, executed into
#           work/team_sam/train.executed.ipynb so the committed teammate log stays as is) -> seed 44 (vendor/m3_bert.py)
#           -> FP16 export. Script logs are appended to work/team_sam/train.log.
# qwen:     qwen3_4b_1024_tw_raw_train/train.ipynb executed in place (logs saved in the cell outputs).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
PY=${PYTHON:-python}
GROUPS_TO_RUN=${*:-team_sam qwen}
stamp() { echo "[$(date '+%F %T')] $*"; }

train_team_sam() {
  local work=$ROOT/work/team_sam
  export DCC_CACHE=$work/cache PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  mkdir -p "$DCC_CACHE"
  local log=$work/train.log
  stamp "team_sam: frame" | tee -a "$log"
  $PY team_sam_train/steps.py frame --cache "$DCC_CACHE" 2>&1 | tee -a "$log"
  stamp "team_sam: TAPT" | tee -a "$log"
  (cd team_sam_train/vendor && $PY m3_tapt.py --out "$DCC_CACHE/tapt_rl") 2>&1 | tee -a "$log"
  stamp "team_sam: seed 0 (train.ipynb)" | tee -a "$log"
  $PY -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir "$work" --output train.executed team_sam_train/train.ipynb 2>&1 | tee -a "$log"
  stamp "team_sam: seed 44 (m3_bert.py)" | tee -a "$log"
  (cd team_sam_train/vendor && $PY m3_bert.py --tag sam3ep_s44 --model "$DCC_CACHE/tapt_rl" --th05 \
    --pw 1.38,1.94,3.55,1.00,2.03,1.13,3.35,3.00,2.45 --lr 1e-5 --seed 44 --epochs 3 --bs 4 --accum 4 --sam 0.05) 2>&1 | tee -a "$log"
  stamp "team_sam: export" | tee -a "$log"
  $PY team_sam_train/steps.py export --cache "$DCC_CACHE" --weights-dir "$work/weights" 2>&1 | tee -a "$log"
}

train_qwen() {
  stamp "qwen: qwen3_4b_1024_tw_raw_train/train.ipynb"
  $PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    qwen3_4b_1024_tw_raw_train/train.ipynb
}

for group in $GROUPS_TO_RUN; do
  case $group in
    team_sam) train_team_sam ;;
    qwen) train_qwen ;;
    *) echo "unknown group: $group (team_sam | qwen)" >&2; exit 2 ;;
  esac
done
stamp "done: $GROUPS_TO_RUN"
