# DCC 2026 대학부 본선 Mission 4 — 학습 기록

제출 안내 PDF 5쪽의 **학습 코드 파일(학습 로그가 포함된 .ipynb)** 과 **최종 제출 체크포인트를 만드는 코드**다. 가중치·데이터·확률 파일은 넣지 않았다(가중치는 `최종 제출/`).

| 미션 | 노트북 | 학습 코드 | 학습 로그 | 체크포인트 생성 |
|---|---|---|---|---|
| **4-1** Qwen3.8-27B + RoBERTa(전사·음성) | `4-1/train_qwen_27B/training.ipynb`, `4-1/train_roberta/training.ipynb`, `4-1/train_roberta/pe1024/training.ipynb` | 각 폴더 `code/` | 각 폴더 `training_logs.txt`, `evidence/` | `4-1/make_checkpoint/convert_qwen38_nf4.py` (+ 학습 산출물 복사, `4-1/README.md`) |
| **4-2** 앞단 3모델 + 생존분석 + 정지 분류기 | `4-2/training.ipynb` | `4-2/code/` (앞단·결합·정지), `4-2/aux_생존분석/code/` (생존분석) | `4-2/logs/run_20261123_0041/`, `4-2/aux_생존분석/logs/` | **`4-2/make_checkpoint/make_4-2_ckpt.sh`** |

- 각 노트북은 `RUN = True`로 학습을 실행한다. 셀 출력은 학습 로그다.
- 모든 학습은 AI-Hub **Training 폴더만** 썼다(학습 fit / 선택 dev 분할). Validation 폴더는 학습에 쓰지 않았다.
- 코드 속 고정 경로·환경변수·외부 식별자와 그 의미: **`경로_정리.md`**
- 학습 환경은 미션·모델별로 다르다(각 `requirements.txt`, 4-2는 `code/uv.lock`). 추론 환경은 `최종 제출/requirements.txt` 하나다.

## 결과 요약 (Validation 3,640통화, 주최측 score.py)
| 미션 | Validation |
|---|---|
| 4-1 | 0.54129 |
| 4-2 | 0.5203 (Macro-F1 .6321 × 조기판단력 .8231) |
