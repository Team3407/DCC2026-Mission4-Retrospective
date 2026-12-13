# Mission 2 — 신고자(1) / 119대원(0) 발화 분류

## 실행 방법

```bash
pip install -r requirements.txt          # CUDA용 torch 2.6.0 (requirements.txt 주석 참고)
python inference.py \
    --audio_dir {wav 폴더} \
    --label_dir {json 폴더} \
    --ckpt_path mission2.zip \
    --output ./outputs/mission2.csv
```

- 실행 한 번으로 `--output` CSV(`audio file name, startAt, endAt, speaker`, 발화 1개 = 1행)를 만든다. 상위 폴더가 없으면 만든다.
- 선택 인자 `--probabilities_out x.npz`: 행 순서 그대로 최종·분기 확률을 저장한다.
- **CUDA GPU가 필요하다.** batch size·스레드 수는 코드에 고정돼 있어 인자로 주지 않는다.
- 인터넷 연결이 필요 없다. 모든 가중치·config·전처리 설정은 `mission2.zip` 안에 있고 `local_files_only=True`로 읽는다. `HF_HUB_OFFLINE=1`도 설정한다.
- 라벨 JSON에서는 각 발화의 `startAt`, `endAt`만 읽는다(`text`, `speaker`, 발화 순서 등은 읽지 않는다). 오디오도 `[startAt, endAt]` 구간 안만 쓴다.

## 폴더 구조

```
inference.py                             제출용 진입점 (mission2.inference.main 호출)
mission2/inference.py                    기존 인자 파싱·실행 본체 (src.m2_submission_v3m_m.run 호출)
src/m2_submission_v3m_m.py               본체: ZIP 검증·압축 해제, 세 분기 추론, 결합, CSV 저장
src/m2_w2v_660hz_ensemble_inference.py   V0 분기 전처리(8 kHz 읽기, w2v 입력 구간, 1초 gate)
src/m2_whisper_*.py, submission_inference_m2_whisper.py
                                         Whisper-medium payload 검증·로드와 window-B 전처리/추론
src/loaders.py, common.py                라벨 JSON에서 startAt/endAt만 꺼내는 로더
mission2.zip                             가중치 체크포인트 (아래 구성)
requirements.txt
```

`mission2.zip` (SHA-256 `aae9b2cf49206149ef0a1db1b6030d6a92c1a8287dc371d12ca49b3506b32215`, 6,115,615,138 B)

| 멤버 | 내용 |
|---|---|
| `manifest.json`, `protocol/…spec.json` | 결합식·threshold·각 파일 SHA-256 |
| `frontier/m2_frontier_v0.zip` | V0: w2v-BERT 2.0 분류기, WavLM-Large rich 인코더(+ECAPA 스타일 임베딩), LightGBM, 각 config/전처리 설정과 분기 코드 |
| `whisper_M/` | Whisper-medium 인코더 + 선형 head, config, 전처리 설정 |
| `whisper_A/`, `whisper_B/` | 개발 단계 Whisper-small (결합 가중치 0, **추론에서 읽지 않음**) |

## 모델

최종 확률 `p = 0.63 · p_V0 + 0.37 · p_Whisper`, 판정 `p >= 0.5 → 1(신고자)`.

| 분기 | 구성 | 입력 |
|---|---|---|
| w2v-BERT 2.0 | 25개 층 adapter → attentive statistics pooling → 256 → MLP | 16 kHz 업샘플, 구간 가운데 6초(최소 0.25초 pad) |
| WavLM-rich | WavLM Large + adapter, pooled 6,400-D + ECAPA 스타일 256-D + 660 Hz 보조 6-D = 6,662-D → LightGBM(400 trees) | 구간 앞 4초 |
| Whisper-medium | 인코더 출력의 유효 프레임 평균 → Linear(1024→1) | 구간 8초 window |

`p_V0`는 발화 길이 ≤ 1초면 `0.5·p_w2v + 0.5·p_rich`, 그보다 길면 `p_w2v`다. 학습은 모두 주최측 Training 데이터만 썼다(Validation은 결합 가중치 등 선택에만 사용, 학습 미사용).

## 계산 효율

### (1) 파라미터 수 (체크포인트 실측)

| 분기 | 파라미터 |
|---|---|
| w2v-BERT 2.0 분류기 | 586,686,403 |
| WavLM-rich (WavLM Large + adapter + pooling + ECAPA 스타일) | 322,850,499 |
| Whisper-medium 인코더 + head | 307,217,409 |
| **합계 (Total)** | **1,216,754,311** |
| **Active (행당 실행)** | **1,216,754,311** |
| (참고) LightGBM | 400 trees, 12,400 leaves, 입력 6,662-D |

세 신경망 분기가 모든 발화에 대해 실행되므로 Active = Total이다(rich 확률은 1초 이하 발화에서만 결합에 쓰인다). ZIP의 Whisper-small A/B는 로드하지 않으므로 위 수치에 넣지 않았다.

### (2) 컴퓨팅 환경

| 항목 | 학습 | 추론 측정 |
|---|---|---|
| GPU | NVIDIA A100 (분기별 단일 GPU 학습) | NVIDIA A100 80GB PCIe 1장 (driver 580.159.03) |
| CPU | — | Intel Xeon Gold 6334 @ 3.60GHz (컨테이너 할당 4코어), torch 스레드 2 |
| 소프트웨어 | Python 3.12, torch 2.6.0, transformers 5.8.1 | Python 3.12.3, torch 2.6.0+cu118, transformers 5.8.1, lightgbm 4.6.0 |
| 정밀도 | — | w2v·rich bf16 autocast, 가중치는 fp32로 저장 |

### (3) Validation 추론 batch size

| 분기 | batch |
|---|---|
| w2v-BERT 2.0 | 8 |
| WavLM-rich | 16 (길이 버킷 묶음) |
| Whisper-medium | 16 |

batch는 학습·특징 계약에 맞춘 고정값이다(배치 내 패딩·정규화가 출력에 영향을 준다).

### (4) Validation 전체 추론시간

측정 조건: 위 (2)의 A100 80GB PCIe 1장을 단독 사용(다른 GPU 프로세스 없음), 위 실행 명령 그대로, 주최측 Validation 3,640통화 / 111,947발화.

| 구간 | 시간 |
|---|---|
| ZIP 검증·압축 해제, 라벨 읽기 | 73 s |
| w2v-BERT 2.0 분기 | 1,181 s |
| WavLM-rich + LightGBM 분기 | 470 s |
| Whisper-medium 분기 | 813 s |
| **전체** | **2,537 s (약 42분)** |
| 발화(샘플)당 평균 | **22.7 ms** (통화당 0.70 s) |

## 성능

주최측 Validation 3,640통화 / 111,947발화, threshold 0.5.

| 실행 | 정답 | 정확도 |
|---|---|---|
| 공식 채점 실행 (이 ZIP, 2026-10-10, A100) | 104,884 / 111,947 | **93.6908%** |
| 위 추론시간 측정 실행 (같은 ZIP·코드, 다른 A100 세션) | 104,881 / 111,947 | 93.6881% |

두 실행은 GPU 연산 결과가 비트 단위로 같지 않아 111,947행 중 11행의 판정이 달랐다(순 3행). 실행 환경(GPU·드라이버)에 따라 이 정도의 차이가 날 수 있다.

## 재현 세부

`mission2.zip`에는 가중치·설정만 있고, 이를 계산하는 코드는 `mission2/` + `src/`에 있다. ZIP만으로는 재현할 수 없고 이 폴더 전체가 필요하다.

### 1. Whisper-medium 분기 (p_M)

| 단계 | 정의 | 코드 |
|---|---|---|
| 구간 읽기 | WAV(8 kHz mono PCM16)에서 `[startAt, endAt]` 샘플만 읽어 `int16 / 32768.0` (float32) | `src/m2_whisper_feasibility_v2.py::crop_wav_8k` |
| 8→16 kHz | `scipy.signal.resample_poly(x, up=2, down=1, window=("kaiser", 5.0))` | `crop_resample_and_window` |
| window "B" | 16 kHz 파형을 앞에서부터 **8초(128,000 샘플) 단위로 연속 분할**한다(crop·중앙 선택 없음, 길이 제한 없음). 마지막 조각은 0으로 패딩. 조각마다 유효 프레임 = `ceil(실제 샘플 수 / 320)` (최대 400) | `split_into_windows` (`WINDOW_SAMPLES["B"]=128000`) |
| log-mel | `WhisperFeatureExtractor(chunk_length=8, dither=0.0)`, `padding="max_length", max_length=128000` → 80×800. **30초 패딩은 하지 않는다** | `extract_window_feature` |
| 인코더 | conv1→GELU→conv2→GELU, 위치 임베딩 **앞 400개만** 더함, 24층, 마지막 `layer_norm`. attention `sdpa`, dropout 0, **fp32** (autocast 없음) | `src/m2_whisper_medium.py::encode_medium_window_b` |
| 풀링 | 한 발화의 모든 8초 조각에서 **유효 프레임만** 이어 붙인 뒤 프레임 평균(패딩 프레임 제외), 마지막 층 출력 사용 | `m2_whisper_feasibility_v2.py::pool_window_frames` |
| 헤드 | `Linear(1024→1)` → `torch.sigmoid` → float64 | `m2_whisper_medium.py::forward_medium_feature_rows`, `src/m2_whisper_deployment.py::run_whisper_medium` |
| 로드·검증 | ZIP `whisper_M/`의 config·전처리·encoder·head를 manifest SHA와 대조한 뒤 strict load | `src/submission_inference_m2_whisper.py::load_whisper_payload` |
| batch | 발화 16개 (한 발화의 8초 조각들은 같은 batch 안에서 함께 인코딩) | `src/m2_submission_v3m_m.py::WHISPER_BATCH` |

manifest의 `frontend_source_sha256`(`fc0c8af4…`)은 `src/m2_whisper_feasibility_v2.py`의 SHA-256이다. `encoder_state_schema_sha256`류는 인코더 state_dict의 키·shape·dtype 목록의 해시로, 로드 시 검사에 쓰인다.

### 2. 결합과 CSV

`src/m2_submission_v3m_m.py::run`이 담당한다.

- **V0** (`run_v0`): ZIP 안의 `frontier/m2_frontier_v0.zip`을 풀어 그 안의 코드(`model_backend.py`, `w2v_model.py`, `m2_660hz_features.py`)로 계산한다.
  - `p_w2v`: batch 8, bf16 autocast, 16 kHz, 구간 가운데 6초, 최소 0.25초 pad.
  - `p_rich`: batch 16, bf16 autocast, 길이 버킷, 앞 4초, 이후 LightGBM.
  - `p_ref = p_w2v` (길이 > 1,000 ms), `0.5·p_w2v + 0.5·p_rich` (≤ 1,000 ms).
- **최종**: `p_final = 0.63·p_ref + 0.37·p_M`. 모든 확률은 float64 배열이며 이 순서로 계산한다. 판정은 `p_final >= 0.5 → 1`.
- **CSV**: 라벨 파일명 바이트 순으로 정렬하고, 파일 안에서는 발화 순서대로 1행씩 쓴다. 헤더는 `audio file name,startAt,endAt,speaker`.
- spec의 `mean_rule: "p_M float64"`는 Whisper 멤버가 M 하나뿐이라는 뜻이다. 즉 p_M을 그대로 float64로 쓴다. A/B는 가중치 0이라 계산하지 않는다.

### 3. V0의 출처

- `frontier/m2_frontier_v0.zip`의 SHA는 `7857777a…dcba3c`다. 2026-09-21 V0 배포 ZIP(`mission2_w2v_660hz_rich_duration_gate.zip`)과 같은 바이트다.
- 이 V0 단독의 공식 점수는 104,695 / 111,947이다. `reference/official_run_20261010/probabilities.npz`의 `p_ref`를 원본 라벨로 채점하면 같은 104,695가 나온다.
- manifest의 `incumbent_v2_zip_sha256`(`48e4b7f2…`)은 V0 해시가 아니다. 이 패키지의 계보 기록으로, V3M 계열이 출발한 이전 단계 후보 ZIP(V2)을 가리킨다. 실행에는 쓰이지 않는다.
- 0.63/0.37 가중치는 같은 V0 출력(`p_ref`) 위에서 골랐다.
  - V3M과 V3M-M 두 공식 실행의 `p_ref`는 비트 단위로 같았다(`reference/official_run_20261010/adoption_gate.json`의 `nested_shared_members_bitwise_equal.p_ref = true`).
  - 이 ZIP의 공식 실행이 104,884를 냈다.

### 4. 실행 환경

- `requirements.txt`: 직접 import하는 패키지의 버전을 고정했다.
- `environment/pip_freeze_full.txt`: 측정 venv의 전체 `pip freeze`(646줄, 시스템 site-packages 포함)다.
- `environment/runtime_info.txt`

| 항목 | 값 |
|---|---|
| OS | Ubuntu 24.04.4 LTS |
| Python | 3.12.3 |
| torch | 2.6.0+cu118 (CUDA 11.8, cuDNN 9.1.0) |
| 주요 패키지 | transformers 5.8.1, lightgbm 4.6.0, numpy 2.5.3, scipy 1.17.1 |
| GPU | NVIDIA A100 80GB PCIe, driver 580.159.03 |

**실행 환경에 따른 차이 (실측)**: 같은 ZIP·코드를 다른 A100 세션에서 돌린 결과(`reference/timing_run_20261012`)를 공식 실행과 비교했다.

| 확률 | 비트 동일 여부 | 최대 차이 | 0.5 판정이 바뀐 행 |
|---|---|---|---|
| p_M (Whisper, fp32) | **비트 동일** | 0 | 0 |
| p_ref (V0, bf16 autocast) | 다름 | 0.081 | 64 |
| p_final | 다름 | 0.051 | **11** (정답 수는 104,884 → 104,881) |

환경 차이는 bf16 autocast를 쓰는 V0 분기에서만 관측됐다.

### 5. 기준 출력물 (`reference/`)

| 파일 | 내용 |
|---|---|
| `official_run_20261010/probabilities.npz` | 공식 실행의 행 키 + `p_ref`, `p_A`, `p_B`(진단용, 가중치 0), `p_M`, `p_final` (float64) |
| `official_run_20261010/predictions.csv` | 공식 실행 CSV (SHA `b5783b5e…`). 2026-10-10에 이 폴더의 `inference.py`로 4개 인자 실행한 CSV와 바이트 동일 |
| `official_run_20261010/official_score.json` | 원본 라벨 독립 채점 결과: 104,884 / 111,947, ZIP SHA 결속 |
| `official_run_20261010/adoption_gate.json` | 이전 제출본 V3M과의 채택 게이트: 같은 행 McNemar, 두 실행 공통 분기 비트 동일 검사 |
| `official_run_20261010/run_report.json`, `probabilities.provenance.json` | 실행 코드·ZIP·장치·batch·분기 런타임 설정 기록 (서버 경로 포함) |
| `timing_run_20261012/` | 추론시간 측정 실행의 CSV, 확률, 로그 |
| `branch_probabilities_20261012/p_w2v.npz`, `p_rich_old.npz` | 같은 ZIP의 V0 분기별 확률(10-12 세션 재계산, 행 키 포함). 공식 실행과 비트 단위로 같지 않다(위 4절) |
| `compare_to_reference.py` | 새 실행의 `--probabilities_out` NPZ를 기준과 비교한다: 행 순서, 확률별 최대 차이, 0.5 판정 변화, (라벨이 있으면) 정확도 |

재현 확인 순서:

```bash
python inference.py --audio_dir … --label_dir … --ckpt_path mission2.zip \
    --output out/mission2.csv --probabilities_out out/p.npz
python reference/compare_to_reference.py --probabilities out/p.npz --label_dir {json 폴더}
```

`p_M`이 비트 단위로 같고 `p_final`의 0.5 판정 변화가 수십 행 이내면, 위 4절에서 관측한 환경 차이 범위다.

## 학습 노트북 (`train_script/`)

첨부된 학습 노트북은 다음 위치에 있다. 배포 체크포인트 `mission2.zip`과 추론 코드는 바꾸지 않았다.

| 구분 | 위치 |
|---|---|
| 01 · W2V-BERT | `train_script/m2W2V/train.ipynb` |
| 02 · WavLM-rich + LightGBM | `train_script/02/02_train_wavlm_rich_lgbm_verify_run.ipynb` |
| 03 · Whisper-medium | `train_script/03/03_train_whisper_medium_colab.ipynb` |

- **01**: `<team-repo>`를 클론하고 노트북의 기준 커밋 `bf9c9d291b91c5c93643fb74c6167495a7cbf538`을 사용했다. 첨부 `01_train.ipynb`를 프로젝트의 `train.ipynb`로 배치했다.
  해당 폴더에서 `uv sync --frozen`으로 Python 3.11 환경을 만든다. 데이터 기본값은 `DCC/data`의 `train` / `valid`이고, SV 초기 가중치 `model_lmft_0.14.pth`도 프로젝트 안에 준비했다.
  경로는 `M2W2V_PROJECT_ROOT`, `M2_DATA_ROOT`, `M2W2V_SV_CHECKPOINT` 환경변수로 지정할 수 있다.
- **02**: 로컬 데이터 기본 경로를 `DCC/data`로 맞췄다. `M2_SMOKE=1`이면 소량 점검 모드이며 `M2_DATA_ROOT`, `M2_OUT_DIR`로 경로를 지정한다.
- **03**: Colab에서는 기존 Google Drive 경로를 사용하고, 로컬에서는 `DCC/data`를 읽는다. `M2W_DATA_ROOT`, `M2W_OUT_DIR`로 경로를 지정한다.
  `M2W_SMOKE=1`, `M2W_SMOKE_STEPS=1`, `M2W_SMOKE_ROWS=2`, `M2W_EVAL=0`으로 짧은 점검을 할 수 있다.
  로컬에서는 자동 패키지 설치를 기본으로 생략한다. 새 환경에 설치하려면 `M2W_INSTALL=1`로 지정한다.

학습 환경은 루트 `requirements.txt`의 **추론 환경과 분리**한다. 01은 `uv.lock`, 02·03은 각 노트북의 환경 셀을 따른다.
특히 Whisper 학습의 Transformers 4.57.6과 제출 추론의 5.8.1을 같은 커널에서 섞지 않는다.

### 소량 실행 확인

RTX 4090 한 장에서 실제 데이터·실제 사전학습 가중치로 아래 경로를 확인했다. 전체 학습이나 전체 평가를 수행한 결과가 아니다.
원래 노트북의 출력은 보존했고 새 점검 산출물은 `<DISK>/m2_notebook_smoke/`에 따로 뒀다.

| 노트북 | 실행 범위 | 확인 결과 |
|---|---|---|
| 01 | 준비 셀 실행; train 2발화 / valid 2발화, batch 2, optimizer 1 step | 데이터 로딩, forward/backward, Trainer 평가, 체크포인트·best_model 저장 |
| 02 | 32발화, batch 2, optimizer 20 step, CPU LightGBM | 660 Hz 특징, joint 학습, 임베딩 추출, LightGBM fit, 저장 가중치 strict reload·예측 |
| 03 | 200통화에서 데이터 준비; batch 2, epoch당 1 step(합계 2 step), internal-valid 평가 생략 | epoch 체크포인트·최종 payload 저장, strict reload·probe; 별도 추론 환경에서 config·state schema 로딩 |

확인 환경: 01은 Python 3.11 / torch 2.7.1 / Transformers 4.57.1, 02는 Python 3.12 / torch 2.10.0 / Transformers 4.57.3,
03은 Python 3.12 / torch 2.10.0 / Transformers 4.57.6이다. 02의 GPU LightGBM build는 확인하지 않았다.
03의 소량 산출물은 전체 학습 88,934 step을 증명하지 않으므로 전체 학습 이력을 요구하는 production provenance 검증에는 사용하지 않는다.
기본 전체 학습 설정은 A100 기준이며, 이번 점검은 RTX 4090에서 그 배치 크기로 전체 학습이 가능하다는 검증이 아니다.

## 독립 추론 환경 확인

2026-10-14 새 Python 3.12 venv에 루트 requirements와 torch 2.6.0+cu118을 설치하고 RTX 4090에서 실제 Validation 4통화를 추론했다.
세 분기 실행 후 CSV 132행의 파일명·발화 startAt/endAt·행 순서·speaker 0/1과 헤더를 확인했다.
실행 시간은 55.8초였으며, 전체 Validation 성능 재평가는 아니다.

