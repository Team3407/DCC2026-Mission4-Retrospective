#!/usr/bin/env bash
# Mission 4-2 제출 체크포인트(최종 제출/checkpoints/dcc_m4_4-2.ckpt) 생성
#
# 입력
#   RUN      학습 실행 폴더 (code/run_all.sh --no-aux 산출물, 예: $DCC_OUT_ROOT/20261123_0041)
#            사용: f1/3_prefix/final.pt, f1/1_tapt/adapted_model/config.json, f2/train/seed0.pt,
#                  f3b/lora_ep2/, f3b/config.json, halt/halt_model.joblib
#   AUX0/1   생존분석 LoRA seed 0·1 폴더 (adapter_config.json, adapter_model.safetensors, head.pt)
#            = aux_생존분석/code/m4_llm_stream.py 학습 산출물 qwen8b-remhaz{,-s1}-ep2
#            (정지 분류기 학습에 쓴 AUX 출력을 만든 바로 그 가중치여야 한다)
#   MODELS   공개 모델 폴더: _MANIFEST.json + Qwen__Qwen3-1.7B-Base + Qwen__Qwen3-8B-Base
#            (code/download_models.py로 받은 폴더. 파일별 sha256을 학습 때 기록과 대조한다)
#
# 단계
#   1) bundle : 학습 가중치 전부 + 결합 무게 + 정지 분류기 + 토크나이저 → bundle.pt (CPU, 약 1분)
#   2) pack   : bundle.pt + Qwen3-1.7B 원본 + Qwen3-8B를 NF4로 미리 변환한 본체 → tar 파일 하나 (GPU 필요, 약 5분)
#               NF4 저장본은 실행 시 양자화한 결과와 텐서 1,658개가 비트 단위로 같은지 확인한 뒤 묶는다.
#
# 환경: code/의 학습 환경(uv) 또는 최종 제출/requirements.txt 환경
set -euo pipefail
RUN=${RUN:?학습 실행 폴더}
AUX0=${AUX0:?생존분석 LoRA seed 0 폴더}
AUX1=${AUX1:?생존분석 LoRA seed 1 폴더}
MODELS=${MODELS:?공개 모델 폴더}
OUT=${OUT:-../../../최종 제출/checkpoints/dcc_m4_4-2.ckpt}
TMP=${TMP:-./bundle.pt}
cd "$(dirname "$0")"

python build_submit_ckpt.py bundle --run "$RUN" \
    --f2-encoder-config "$RUN/f1/1_tapt/adapted_model/config.json" \
    --aux-lora "$AUX0" "$AUX1" --models-root "$MODELS" \
    --name noaux-20261123_0041 --out "$TMP"
python build_submit_ckpt.py pack --bundle "$TMP" --models-root "$MODELS" --out "$OUT"
sha256sum "$OUT"
