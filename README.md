# DCC 2026 대학부 본선 Mission 4 — 최종 회고 (Team 3407)

119 신고 통화를 발화 단위로 스트리밍하며 환자 증상(9개 클래스)을 조기에 예측하는 과제의 최종 제출 재현 코드(학습 + 추론)와 발표 자료입니다.

| 미션 | 과제 | 최종 결과 (Validation) |
|---|---|---|
| 4-1 | 누적 발화 증상 분류 (매 발화마다 판정) | **0.540** |
| 4-2 | 조기 종료 판단 (언제 멈추고 판정할지) | **0.523** · 평균 종료 시점 10.4 발화 / 통화 평균 30.8 발화 |

증상 클래스: 고열 · 구토 · 두통 · 복통 · 어지러움 · 열상 · 오심 · 전신쇠약 · 호흡곤란

## 사용한 방식

### 4-1: 텍스트 LLM + 음성 결합 RoBERTa 앙상블 (`model.py`, `models/`)
- **Qwen3.8-27B (NF4 4비트) + LoRA**: 전사 텍스트만 입력, 마지막 토큰 hidden → 9증상 분류. 단독 0.536.
- **음성 결합 RoBERTa (KLUE RoBERTa-large)**: 12/16/20층 뒤에 Qwen3-Omni AuT 음성 표현을 cross-attention으로 주입.
  - 발화 내 양방향 / 발화 간 인과(block-causal) 마스크로 스트리밍 추론과 한 번에 전체 학습을 함께 처리.
  - **게이트 누적 헤드**: 토큰별 게이트·값을 누적 평균해 확률 급변을 줄임.
  - 손실 `ℒ = 0.3·ℒ_BCE + ℒ_softJaccard`: 채점식(Jaccard)을 직접 최적화. 단독 0.534.
- 두 모델의 확률을 **증상별 가중치**(`checkpoints/ensemble.pt`)로 섞고 0.5 기준으로 판정.
- 성능 흐름: 예선 M3 RoBERTa 0.473 → soft Jaccard 0.527 → 음성 추가 0.534 → 앙상블 0.540

### 4-2: 앞단 앙상블 + 생존분석 + 정지 분류기 (`dcc_m4_model.py`)
- **앞단 증상 판정** (텍스트만): KLUE RoBERTa [CLS] · RoBERTa-LAAT(블록 인과) · Qwen3-1.7B-Base+LoRA를 `.5 / .2 / .3`로 결합, p ≥ 0.5.
- **① 생존분석**: Qwen3-8B-Base(NF4) + LoRA 2-seed. 정답 증상이 처음 언급될 때까지 남은 발화 수(1–2 · 3–5 · 6–10 · 11+ 구간)의 위험률을 예측 → "남은 정보가 더 있는가?"를 요약 특징 20개로 제공.
- **② 정지 분류기**: HistGradientBoosting 6개 평균. 각 시점의 "지금 멈추는 것이 이득인가"를 정답으로 정책 반복(3회) 학습. 5번째 발화부터 P ≥ 0.5이면 멈춤.
- 성능 흐름: 규칙 기반 정지(확신도 ≥ 0.8) 0.488 → 정지 분류 0.513 → + 생존분석 0.523

두 미션 모두 지금까지 받은 발화만 누적하며, 대화 전체 길이·화자·시각·파일명은 쓰지 않습니다. 자세한 분석과 실패 실험은 [`presentation/`](presentation/)의 발표 자료(Appendix A–F)를 참고하세요.

## 파일 구조

```
.
├── README.md
├── inference.py                  # 주최측 템플릿 + Predictor 구현 (4-1·4-2 공통 진입점)
├── requirements.txt              # 추론 환경 (Python 3.12, CUDA 12.8)
├── asset_manifest.json           # 원본 제출물의 파일별 크기·sha256
│
├── model.py                      # 4-1 StreamingEnsemble (Qwen + 음성 RoBERTa 혼합)
├── models/
│   ├── aut.py                    # Qwen3-Omni AuT 음성 인코더 로더
│   ├── qwen35_cls/stream.py      # Qwen3.8 텍스트 스트리밍 분류기
│   └── roberta_xattn/model.py    # 음성 cross-attention RoBERTa + 누적 헤드
├── dcc_m4_model.py               # 4-2 Engine (F1·F2·F3b 앞단, 생존분석 AUX, 정지 HGB)
│
├── assets/                       # 공개 기반 모델 설정·토크나이저 (가중치 제외)
│   ├── aut/                      #   audio_tower.safetensors 필요
│   ├── qwen38_nf4/               #   model-0000{1..4}-of-00004.safetensors 필요
│   └── roberta/
├── checkpoints/
│   └── ensemble.pt               # 4-1 증상별 혼합 가중치·경로 설정 (가중치 아님)
│
├── training/                     # 학습 재현 코드 (노트북 셀 출력 = 학습 로그)
│   ├── README.md                 #   학습 기록 개요
│   ├── 경로_정리.md               #   코드 속 고정 경로·환경변수 의미
│   ├── 4-1/
│   │   ├── train_qwen_27B/       #   Qwen3.8-27B LoRA 분류기 (training.ipynb, code/, evidence/)
│   │   ├── train_roberta/        #   음성 결합 RoBERTa (training.ipynb, code/, pe1024/ = 1024 위치 확장)
│   │   └── make_checkpoint/      #   Qwen3.8 NF4 변환
│   └── 4-2/
│       ├── code/                 #   dcc_m4_pipeline.py (앞단 3모델·결합·정지 분류기), run_all.sh, splits/
│       ├── aux_생존분석/          #   Qwen3-8B 생존분석 학습 코드·로그
│       ├── logs/                 #   최종 학습 실행 로그 (run_20261123_0041)
│       ├── make_checkpoint/      #   dcc_m4_4-2.ckpt 생성 스크립트
│       └── training.ipynb
│
└── presentation/
    ├── DCC2026_Mission4_최종발표.pptx
    └── DCC2026_Mission4_최종발표.pdf
```

## 재현

### 학습
- 데이터: AI-Hub 119 신고 통화 **Training 폴더만** 사용 (팀 분할 fit 26,284 / dev 2,916통화). Validation은 평가에만 사용.
- 4-1: `training/4-1/*/training.ipynb`에서 `RUN = True`로 실행. 환경은 각 폴더 `requirements.txt`.
- 4-2: `training/4-2/code/`에서 `source config.env && ./run_all.sh` (환경 `uv.lock`, 자세한 내용은 `README_재현프로젝트.md`). 체크포인트는 `training/4-2/make_checkpoint/make_4-2_ckpt.sh`로 묶음.
- 경로가 학습 서버 기준으로 남아 있는 부분은 `training/경로_정리.md`를 보고 맞춥니다.

### 추론
대용량 가중치(약 28 GB)는 레포에 포함하지 않았습니다. 원본 제출물 `DCC2026_최종제출.zip`에서 아래 파일을 같은 경로에 두면 됩니다 (`asset_manifest.json`의 sha256으로 확인 가능).

| 경로 | 용도 |
|---|---|
| `assets/aut/audio_tower.safetensors` | 4-1 음성 인코더 |
| `assets/qwen38_nf4/model-0000{1..4}-of-00004.safetensors` | 4-1 Qwen3.8 NF4 본체 |
| `checkpoints/qwen38_text.pt`, `checkpoints/roberta_public.pt` | 4-1 학습 가중치 |
| `checkpoints/dcc_m4_4-2.ckpt` | 4-2 학습 가중치 + Qwen 본체 묶음 |

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python inference.py --mission 4-1 \
    --audio_dir {wav 폴더} --label_dir {json 폴더} --ckpt_path checkpoints/ensemble.pt --output outputs/mission4-1.csv

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python inference.py --mission 4-2 \
    --audio_dir {wav 폴더} --label_dir {json 폴더} --ckpt_path checkpoints/ensemble.pt --output outputs/mission4-2.csv
```

- GPU 전용 (4-1: RTX 4090 24 GB, 4-2: RTX 4080 SUPER 16 GB에서 확인). 네트워크 불필요.
- 4-2는 처음 실행할 때 `dcc_m4_4-2.ckpt`를 캐시 폴더에 한 번 풉니다(약 11 GB). 위치: `$DCC_M4_CACHE` → 체크포인트 옆 `.dcc_m4_4-2.ckpt.unpacked/` → 임시 폴더.

## 팀 3407
이현석(팀장) · 김진수 · 백성현 · 이태호 · 장윤상
