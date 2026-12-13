# m3_inference

Mission 3(119 신고 통화 → 증상 9종 멀티라벨) 제출용 추론 프로젝트다.
모델 3개의 확률을 증상별 `a/n` 가중치로 섞고 **0.5**로 판정한다. 세 모델 모두 같은 입력(발화 원문을 파일 순서대로 공백 연결)을 읽는다.

## 구성

```text
m3_inference/
├── inference.py            # CLI: 데이터 → CSV
├── models.py               # 모델별 로딩·확률 계산
├── preprocess.py           # JSON 읽기, 입력 텍스트 생성(모든 모델 공통)
├── config/ensemble.yaml    # 모델 경로, 증상별 가중치(a/n, n ≤ 8, 모든 모델 ≥ 1/n), threshold
├── weights/
│   ├── team_sam/           # 팀원 SAM seed 0, 44 (+ backbone config/tokenizer)
│   └── qwen3_4b_1024_tw_raw/  # Qwen3-4B-Instruct-2507 원본(base) + LoRA adapter
├── team_sam_train/         # train.ipynb: 팀원 SAM seed 0 학습 노트북(실행 로그 포함), steps.py: 학습 프레임·FP16 내보내기
│                           # (vendor/: 팀원 학습 스크립트 원본, splits/: fit·dev 목록)
├── qwen3_4b_1024_tw_raw_train/  # train.ipynb: Qwen3-4B QLoRA 1024 재현
├── train_common/           # Qwen 학습 코드(Hydra), 학습 프레임 생성, 노트북 공용 실행 도구
├── train_all.sh            # 두 모델 묶음(team_sam, qwen)을 원래 설정으로 재학습
├── data -> ../data         # 기본 데이터 경로
└── requirements.txt
```

| 모델 | 입력 | 정밀도 |
|---|---|---|
| `team_sam_s0`, `team_sam_s44` | 발화 텍스트를 파일 순서대로 공백 연결, 512 토큰 | bf16 autocast |
| `qwen3_4b_1024_tw_raw` | 위와 같은 원문 텍스트, 1024 토큰 | NF4 4-bit + LoRA (CUDA 필요) |

## 실행

```bash
pip install -r requirements.txt
python inference.py --audio_dir {wav folder} --label_dir {json folder} --ckpt_path {checkpoint folder} --output ./outputs/mission3.csv
python inference.py --label_dir ./data/valid/label --ckpt_path ./weights --output ./outputs/mission3.csv
python inference.py --label_dir ./data/valid/label --ckpt_path ./weights --evaluate  # JSON의 symptom으로 Macro-F1 출력
```

- `--audio_dir`: wav 폴더. 제출 명령 형식에 맞춰 받기만 하고 쓰지 않는다(모든 모델이 JSON 전사 텍스트만 읽는다). 생략해도 된다.
- `--label_dir`: 통화 라벨 JSON(`*.json`)이 들어 있는 폴더. 기본 `./data/valid/label`.
- `--ckpt_path`: 체크포인트 폴더(`team_sam/`, `qwen3_4b_1024_tw_raw/`를 담은 `weights/`). 기본 `./weights`.
  앙상블이 모델 3개(SAM 체크포인트 2개, Qwen 기반 모델 + adapter)라 파일 하나가 아니라 폴더를 받는다.
  `config/ensemble.yaml`의 모델 경로는 이 폴더 기준이다.
- 출력 CSV: `label file name, symptom` 열, utf-8-sig. 증상은 `['구토', '오심']` 형식이고,
  0.5를 넘는 증상이 없으면 `[]`다.
- `--save-probabilities`: 모델별 확률과 혼합 확률을 같은 이름의 `.npz`로 저장한다.
- JSON에서는 `utterances`(text, speaker, startAt)만 읽는다. 오디오는 쓰지 않는다.
- 2026-10-14 새 Python 3.10 venv에 requirements를 설치하고 RTX 4090에서 실제 valid 4통화를 추론했다.
  CSV 4행의 파일명·순서·증상 목록과 헤더를 확인했다(전체 valid 재평가는 아님).

## 재학습 (weights 재현)

```bash
CUDA_VISIBLE_DEVICES=0 bash train_all.sh             # team_sam(seed 0, 44) → Qwen
CUDA_VISIBLE_DEVICES=0 bash train_all.sh team_sam    # 한 묶음만: team_sam | qwen
```

데이터는 `./data/train`(학습)과 `./data/valid`(점수 계산용)를 읽는다.
새 가중치는 `work/team_sam/weights/team_sam/`, `work/qwen3_4b_1024_tw_raw/weights/`에 두며 `weights/`는 건드리지 않는다.

- **team_sam**: `steps.py frame`(학습 프레임 `calls.parquet`) → `vendor/m3_tapt.py`(TAPT) →
  `train.ipynb`(seed 0) → `vendor/m3_bert.py`(seed 44) → `steps.py export`(FP16 + backbone config·tokenizer).
  `train.ipynb`는 팀원이 seed 0을 학습한 실행 기록(RTX 4070 SUPER, 5,185초, BEST dev 0.6566, valid 0.6627)을 셀 출력에 담고 있다.
  `train_all.sh`는 이 기록을 덮어쓰지 않도록 실행 결과를 `work/team_sam/train.executed.ipynb`에 저장한다.
  나머지 단계의 로그는 `work/team_sam/train.log`에 쌓인다.
- **qwen**: `qwen3_4b_1024_tw_raw_train/train.ipynb`를 제자리에서 실행해 로그를 셀 출력에 남긴다.
  같은 로그가 `work/qwen3_4b_1024_tw_raw/train.log`에도 쌓인다.

| 묶음 | 단계 (원래 설정) | 내보내는 파일 |
|---|---|---|
| `team_sam` | 팀원 frame(fit 26,284 / dev 2,916 고정 목록) → TAPT 3ep(lr 2e-5, 8×4, seed 0) → pos_weight 고정 벡터, SAM ρ 0.05, 3ep, lr 1e-5, bf16, dev @0.5 최고 epoch; seed 0은 8×2, seed 44는 4×4(실효 배치 16) → FP16 저장 | `team_sam/sam3ep_s{0,44}.pt`, `team_sam/backbone/*` |
| `qwen` | 원문 텍스트(`preprocess.raw_text`), NF4 + LoRA r16/α32/0.05, pos_weight=(1−t)/t, 1024 토큰, batch 16, lr 2e-4, 2ep, seed 0 → epoch 2 | `qwen3_4b_1024_tw_raw/adapter/*` |

- 데이터: `{data}/train/label/*.json` 29,200건 전부. `team_sam`의 valid fold는 점수만 계산하고 학습·선택에 쓰지 않는다.
- 팀원 코드는 `vendor/`에 원본(<team-repo> `116ad58`)에 함수 주석만 더해 두고 실행한다(코드는 원본과 같다).
  Qwen 학습 코드는 `train_common/`에 mission3_symptom `a0777f4`의 QLoRA 학습기를 가져와, 학습 프레임만 원문 텍스트로 만든다.
- 같은 코드·seed라도 GPU, 라이브러리 버전, bf16 연산 차이로 결과가 비트 단위로 같지는 않다.
  원래 학습 환경: 팀원 SAM은 RTX 4070 SUPER(Windows), Qwen은 RTX 4090.
- 시간: Qwen 약 5시간 40분(RTX 4090 실측), team_sam seed 0 약 1시간 26분(RTX 4070 SUPER 실측).
- 디스크: `work/`에 약 10GB가 필요하다.

## 체크포인트

가중치(약 9GB)는 Git에 포함하지 않는다. Google Drive 폴더
[`m3_inference_weights`](<team-drive-folder>)에서
받아 `weights/` 아래에 같은 구조로 둔다. 자세한 내용은 [`weights/README.md`](weights/README.md)에 있다.

## 앙상블 가중치

`config/ensemble.yaml`의 `weights`에 증상별로 적는다. 분수 문자열(`"1/8"`)로 적고, 각 행의 합은 1이어야 한다.

가중치는 다음 규칙으로 골랐다.
- 모든 모델의 분자 `a ≥ 1`이다. 즉 모든 증상에서 3개 모델을 다 쓴다.
- `n ≤ 8`이다.
- 이 조건을 만족하는 후보 52개 중 증상별 test F1이 최대인 것을 고른다.

| 평가 (test, 0.5) | Macro-F1 |
|---|---:|
| 고른 가중치 (가중치를 고른 데이터라 낙관적) | 0.6711 |
| 같은 규칙의 5-fold 교차적합 | 0.6657 |
| 3모델 균등 평균 | 0.6667 |
| 단일 최고 (team_sam_s0) | 0.6636 |

확률은 이 프로젝트로 추론한 결과를 그대로 썼다. Qwen은 이 환경에서 학습·추론했다.
팀원 SAM(bf16)은 원래 학습 환경의 확률과 하드웨어·라이브러리 차이로 최대 0.006–0.008 다르다.

이전 4모델 구성(팀원 SAM s0·s44, 우리 RoBERTa `roberta_sam3_s11`, 화자 태그 입력 Qwen)은 test 0.6691, 교차적합 0.6625, 균등 평균 0.6631이었다.
태그 입력 Qwen을 원문 입력 Qwen으로 바꾸고 RoBERTa를 빼면 세 수치가 모두 오른다.
