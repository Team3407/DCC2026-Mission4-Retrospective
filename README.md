# DCC 2026 대학부 — 회고 (Team 3407)

2026 데이터+AI 크리에이터 캠프 대학부에서 119 신고 통화 데이터(AI-Hub)로 푼 예선 Mission 1~3과 본선 Mission 4의 재현 코드·발표 자료를 모았습니다. 본선 최우수상을 받았습니다.

| 단계 | 미션 | 과제 | 방식 | 결과 |
|---|---|---|---|---|
| 예선 | [Mission 1](preliminary/mission1) | 목소리로 신고자 성별 분류 | WavLM-SV ×2 + TitaNet-L 확률 결합 | 정확도 98.85% |
| 예선 | [Mission 2](preliminary/mission2) | 발화별 신고자 / 119대원 구분 | w2v-BERT 2.0 · WavLM-Large+LightGBM · Whisper-medium 결합 | 정확도 93.69% |
| 예선 | [Mission 3](preliminary/mission3) | 전사 텍스트로 증상 9종 멀티라벨 분류 | KLUE RoBERTa SAM ×2 + Qwen3-4B QLoRA 증상별 가중 앙상블 | Macro-F1 0.666 (5-fold) |
| 본선 | [Mission 4-1](mission4) | 발화 스트리밍 누적 증상 분류 | Qwen3.8-27B + 음성 결합 RoBERTa 앙상블 | 0.540 |
| 본선 | [Mission 4-2](mission4) | 증상 조기 판정 (언제 멈출지) | 앞단 3모델 + 생존분석 + 정지 분류기 | 0.523 |

수치는 각 미션 문서·발표 자료의 Validation 기준입니다.

---

## 예선 (Mission 1~3)

발표 자료: [`preliminary/presentation/DCC2026_예선발표.pdf`](preliminary/presentation/DCC2026_예선발표.pdf)

### Mission 1 — 신고자 성별 분류 (`preliminary/mission1`)
- 신고자(speaker 1) 구간만 이어 붙여 사용. 텍스트는 쓰지 않음.
- `0.547 × WavLM-SV` + `0.112 × WavLM-SV(660 Hz 마스킹 톤 제거 입력)` + `0.341 × TitaNet-L`, 판정 0.5.
- `mission1_training.ipynb` 한 번 실행으로 환경 구성 → 세 모델 학습 → `checkpoint.pt` 생성. `m1_training_runs/`에 학습 프로토콜·소스·리포트.

### Mission 2 — 신고자 / 119대원 발화 분류 (`preliminary/mission2`)
- 각 발화의 `[startAt, endAt]` 음성만 사용.
- V0 분기(w2v-BERT 2.0 SV 분류기 + WavLM-Large rich 임베딩 → LightGBM)와 Whisper-medium 인코더 분류기를 `0.63 · p_V0 + 0.37 · p_Whisper`로 결합.
- 학습: `train_script/m2W2V`(w2v-BERT), `train_script/02`(WavLM rich + LightGBM), `train_script/03`(Whisper-medium, Colab).

### Mission 3 — 증상 9종 멀티라벨 분류 (`preliminary/mission3`)
- 발화 원문을 공백으로 이어 입력. KLUE RoBERTa-large(TAPT → SAM, seed 0·44) 2개 + Qwen3-4B-Instruct QLoRA(1024 토큰)를 증상별 `a/n` 가중치로 섞고 0.5로 판정.
- 학습: `team_sam_train/`, `qwen3_4b_1024_tw_raw_train/`, 일괄 재학습 `train_all.sh`.

---

## 본선 (Mission 4)

발표 자료: [`mission4/presentation/DCC2026_Mission4_최종발표.pdf`](mission4/presentation/DCC2026_Mission4_최종발표.pdf) · [pptx](mission4/presentation/DCC2026_Mission4_최종발표.pptx)

119 신고 통화를 발화 단위로 하나씩 받으며 증상 9종(고열 · 구토 · 두통 · 복통 · 어지러움 · 열상 · 오심 · 전신쇠약 · 호흡곤란)을 예측합니다. 대화 전체 길이는 쓸 수 없습니다.

### 4-1: 텍스트 LLM + 음성 결합 RoBERTa 앙상블 (`model.py`, `models/`)
- **Qwen3.8-27B (NF4) + LoRA**: 전사 텍스트만 입력, 마지막 토큰 hidden → 9증상. 단독 0.536.
- **음성 결합 RoBERTa (KLUE RoBERTa-large)**: 12/16/20층 뒤에 Qwen3-Omni AuT 음성 표현을 cross-attention으로 주입.
  - 발화 내 양방향 / 발화 간 인과(block-causal) 마스크로 스트리밍 추론과 한 번에 전체 학습을 함께 처리.
  - **게이트 누적 헤드**로 확률 급변을 줄임. 손실 `0.3·BCE + soft Jaccard`로 채점식을 직접 최적화. 단독 0.534.
- 두 모델을 증상별 가중치(`checkpoints/ensemble.pt`)로 섞고 0.5로 판정.
- 흐름: 예선 M3 RoBERTa 0.473 → soft Jaccard 0.527 → 음성 추가 0.534 → 앙상블 0.540

### 4-2: 앞단 앙상블 + 생존분석 + 정지 분류기 (`dcc_m4_model.py`)
- **앞단 판정** (텍스트만): KLUE RoBERTa [CLS] · RoBERTa-LAAT(블록 인과) · Qwen3-1.7B-Base+LoRA를 `.5 / .2 / .3`로 결합.
- **① 생존분석**: Qwen3-8B-Base(NF4) + LoRA 2-seed. 정답 증상이 처음 언급될 때까지 남은 발화 수 구간(1–2 · 3–5 · 6–10 · 11+)의 위험률 → 요약 특징 20개.
- **② 정지 분류기**: HistGradientBoosting 6개 평균. "지금 멈추는 것이 이득인가"를 정책 반복(3회)으로 학습. 5번째 발화부터 P ≥ 0.5이면 멈춤.
- 흐름: 규칙 기반 정지 0.488 → 정지 분류 0.513 → + 생존분석 0.523 (평균 10.4발화에 멈춤 / 통화 평균 30.8발화)

---

## 파일 구조

```
.
├── README.md
├── preliminary/                        # 예선
│   ├── presentation/DCC2026_예선발표.pdf
│   ├── mission1/                       # 성별 분류
│   │   ├── inference.py, m1_schema34.py, checkpoint_io.py, ...
│   │   ├── mission1_training.ipynb     #   학습 노트북 (셀 출력 = 로그)
│   │   └── m1_training_runs/<run>/     #   학습 프로토콜·소스·리포트
│   ├── mission2/                       # 화자 구분
│   │   ├── inference.py, mission2/, src/   # 추론 (V0 + Whisper 결합)
│   │   ├── train_script/{02,03,m2W2V}/     # 분기별 학습
│   │   └── reference/                      # 공식 채점 실행 기록
│   └── mission3/                       # 텍스트 증상 분류
│       ├── inference.py, models.py, preprocess.py, config/ensemble.yaml
│       ├── team_sam_train/, qwen3_4b_1024_tw_raw_train/, train_common/
│       └── train_all.sh
│
└── mission4/                           # 본선 (실제 제출 코드)
    ├── inference.py                    # 주최측 템플릿 + Predictor (4-1·4-2 공통)
    ├── model.py, models/               # 4-1 StreamingEnsemble
    ├── dcc_m4_model.py                 # 4-2 Engine
    ├── requirements.txt, asset_manifest.json
    ├── assets/                         # 공개 기반 모델 설정·토크나이저 (가중치 제외)
    ├── checkpoints/ensemble.pt         # 4-1 증상별 혼합 가중치
    ├── training/                       # 학습 코드·노트북·로그
    │   ├── 4-1/{train_qwen_27B, train_roberta, make_checkpoint}/
    │   ├── 4-2/{code, aux_생존분석, logs, make_checkpoint}/
    │   └── 경로_정리.md
    └── presentation/                   # 최종 발표 pptx · pdf
```

## 재현

- **가중치는 포함하지 않았습니다** (미션당 수 GB~수십 GB). 각 미션 README에 필요한 파일과 위치가 있고, 받아서 같은 경로에 두면 됩니다.
- 데이터는 AI-Hub 119 신고 통화 데이터를 따로 받아야 합니다. 모든 학습은 Training 폴더만 썼습니다.
- 공개용으로 학습 서버 경로와 팀 내부 링크를 `<WORK>`, `<HOME>`, `<DATA>`, `<team-repo>`, `<team-drive-folder>` 등으로 치환했습니다 (`mission4/training/경로_정리.md` 참고).

### Mission 4 추론
```bash
cd mission4
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python inference.py --mission 4-1 \
    --audio_dir {wav 폴더} --label_dir {json 폴더} --ckpt_path checkpoints/ensemble.pt --output outputs/mission4-1.csv
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python inference.py --mission 4-2 \
    --audio_dir {wav 폴더} --label_dir {json 폴더} --ckpt_path checkpoints/ensemble.pt --output outputs/mission4-2.csv
```
- 필요한 가중치: `assets/aut/audio_tower.safetensors`, `assets/qwen38_nf4/model-0000{1..4}-of-00004.safetensors`, `checkpoints/{qwen38_text.pt, roberta_public.pt, dcc_m4_4-2.ckpt}` (`asset_manifest.json`에 sha256).
- GPU 전용 (4-1: RTX 4090 24 GB, 4-2: RTX 4080 SUPER 16 GB). 4-2는 첫 실행 때 `dcc_m4_4-2.ckpt`를 캐시에 풉니다(약 11 GB).

### Mission 4 학습
- 4-1: `mission4/training/4-1/*/training.ipynb`에서 `RUN = True`로 실행.
- 4-2: `mission4/training/4-2/code/`에서 `source config.env && ./run_all.sh` (자세한 내용은 `README_재현프로젝트.md`).

예선 미션의 실행 방법은 각 폴더의 `README.md`를 참고하세요.

## 팀 3407
이현석(팀장) · 김진수 · 백성현 · 이태호 · 장윤상
