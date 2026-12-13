#!/usr/bin/env bash
# 전체 재학습 (A100 40GB 기준)
#   ./run_all.sh            F1 → F2 → F3b → AUX(8B 생존분석) seed 0·1 → 결합 → 정지 분류기   약 17시간
#   ./run_all.sh --no-aux   AUX 학습 생략, config.env의 DCC_AUX 기존 출력 사용(없으면 시작 전 오류)   약 5~5.5시간
# 산출: $DCC_OUT_ROOT/<날짜_시각>/
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env
OUT="$DCC_OUT_ROOT/$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
cp dcc_m4_pipeline.py "$OUT/dcc_m4_pipeline.used.py"      # 실행한 코드 사본(재현 기록)
uv run --frozen python -u dcc_m4_pipeline.py all --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/all.out"
