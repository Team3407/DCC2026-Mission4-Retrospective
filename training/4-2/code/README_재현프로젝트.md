# DCC 2026 Mission 4-2 최종 모델 재현 학습

통화 전사를 한 발화씩 받으며 9개 증상을 예측하고 언제 판단을 멈출지 정하는 모델의 **전체 재학습 프로젝트**다.
코드는 파일 하나(`dcc_m4_pipeline.py`), 경로는 설정 파일 하나(`config.env`), 환경은 `uv.lock`(또는 `requirements.txt`)로 고정했다.

| 구성 | 모델 | 입력 | 학습 |
|---|---|---|---|
| F1 | KLUE RoBERTa-large, 접두 적응 [CLS] 분류기 | 앞 t개 발화 (512토큰) | TAPT 2ep → 통화 전체 SAM 3ep → 접두 K=2 SAM 1ep |
| F2 | KLUE RoBERTa-large, 블록 인과 마스크 + 인과 LAAT | 통화 전체 1회 forward (512토큰) | F1 TAPT 인코더에서 SAM 2ep |
| F3b | Qwen3-1.7B-Base bf16 + LoRA r16 | 72토큰 지시문 + 발화별 줄바꿈 (1,024토큰) | 2ep, epoch 2 사용 |
| AUX | Qwen3-8B-Base NF4 + LoRA, 생존분석(키워드 첫 언급까지의 이산 위험률) | 발화 이어붙임 (1,024토큰) | seed 0·1 각 2ep → epoch 2 출력 평균 → 정지 특징 20열 |
| 결합 | 확률 가중 평균 F1 .5 / F2 .2 / F3b .3 | | |
| 정지 | HistGradientBoosting 6개 배깅, 정책 반복 3회, 특징 99열 | 그 시점까지의 결합 확률·AUX | dev 2,916통화 |

판정은 p ≥ .5, 정지는 P ≥ .5로 고정한다. 증상별 문턱과 top-1 채움은 쓰지 않는다. speaker·시각·메타데이터는 어떤 모델의 입력에도 넣지 않는다. 학습은 fit 26,284통화, 선택은 dev, Validation은 보고용이다.

## 0. 요구 사항
- **OS:** Linux x86_64. NVIDIA GPU와 CUDA 12.8 이상을 지원하는 드라이버가 필요하다. 원 실험은 A100 40GB(fGPU 0.5), CPU 2코어, RAM 60GB였다.
  - 실측 VRAM 최대: F1 TAPT 11GB, F3b 8.3GB(800통화 시점), AUX 26GB.
  - 나머지 단계의 값은 실행 로그 `metrics.jsonl`의 `mem_peak_gib`에 남는다.
- **uv:** 0.10 이상(<https://docs.astral.sh/uv/>). Python 3.12는 uv가 받는다.
- **디스크:** 모델 약 21GB(`--no-aux`면 4.6GB), 학습 산출물 약 16GB.
- **인터넷:** 환경 설치와 모델 다운로드에만 필요하다. 학습은 오프라인으로 돈다.

## 1. 폴더 구성
```
dcc_m4_repro/
  README.md               이 문서
  config.env              ★ 경로·실행 환경 (여기만 고치면 됨)
  dcc_m4_pipeline.py      전체 학습 코드 (F1·F2·F3b·AUX·결합·정지, 팀 공용 지표 코드 내장)
  download_models.py      사전학습 모델 다운로드 (커밋 고정 + sha256 매니페스트)
  run_all.sh              전체 재학습 한 번에
  pyproject.toml · uv.lock · .python-version · requirements.txt   환경 고정
  splits/fit.txt, dev.txt  학습(fit 26,284)·선택(dev 2,916) 분할 — 통화 파일 stem 목록
```
학습에 필요한 것만 담았다. 비교·검증용 기준 자료와 기존 AUX 출력은 포함하지 않는다.

## 2. 설치
```bash
cd dcc_m4_repro
uv sync --frozen                 # .venv 생성 (torch 2.11.0+cu128 등 uv.lock 그대로)
uv run --frozen python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.11.0+cu128 True
```
uv를 못 쓰면 `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`로 설치한다. 이때 Python은 3.12여야 한다.

## 3. 데이터 배치
AI-Hub 원본 **라벨 json만** 쓴다(음성 wav는 쓰지 않음). `config.env`의 `DCC_DATA_ROOT` 아래에 다음처럼 둔다.
```
$DCC_DATA_ROOT/train/label/*.json    학습 데이터 (fit·dev 분할은 splits/가 정함)
$DCC_DATA_ROOT/valid/label/*.json    공식 Validation 3,640통화 (보고용)
```
- 서울 구급만 걸러 9증상 정답이 있는 통화를 쓴다. 코드가 json 필드로 거른다.
- 분할 목록에 있는데 데이터에 없는 통화가 있으면 오류로 멈춘다.

## 4. 모델 다운로드
```bash
source config.env
uv run --frozen python download_models.py            # KLUE, Qwen3-1.7B-Base, Qwen3-8B-Base (기본 실행용)
uv run --frozen python download_models.py --no-8b    # 8B 제외 (--no-aux 실행용)
```
- 원 실험과 같은 커밋으로 받는다.

  | 모델 | 커밋 | 용도 |
  |---|---|---|
  | klue/roberta-large | `28d91120…` | F1·F2 |
  | Qwen/Qwen3-1.7B-Base | `ea980cb0…` | F3b |
  | Qwen/Qwen3-8B-Base | `49e3418f…` | AUX |

- 받는 곳은 `$DCC_MODELS_ROOT/<org>__<name>/`이다. 파일별 sha256은 `_MANIFEST.json`에 기록된다.
- HF 캐시는 쓰지 않는다. 이미 받은 모델은 sha256이 같으면 건너뛴다.

## 5. 실행
```bash
vi config.env                 # DCC_DATA_ROOT, DCC_MODELS_ROOT, DCC_OUT_ROOT (필요하면 UV_CACHE_DIR)
./run_all.sh                  # 기본: AUX(생존분석 8B)까지 전부 학습 — 약 17시간
./run_all.sh --no-aux         # AUX 학습 생략, 기존 AUX 출력 사용 — 약 5~5.5시간
```
산출물은 `$DCC_OUT_ROOT/<날짜_시각>/`에 생긴다. 장시간 작업이라 `nohup ./run_all.sh > run.out 2>&1 &`나 tmux로 띄운다.

### AUX와 `--no-aux`
정지 분류기는 AUX의 출력 20열을 특징으로 쓴다(rem 1, 향후 5발화 첫 언급 확률 p5 9, q 9, s 1).

| 실행 | AUX 처리 | 필요한 것 |
|---|---|---|
| 기본 | seed 0·1 학습(각 약 5시간 50분) → `aux/avg/aux_{dev,valid}.npz` → 정지 분류기 입력 | Qwen3-8B-Base |
| **`--no-aux`** | AUX를 학습하지 않고 **기존 AUX 출력**을 정지 분류기 입력으로 쓴다 | `config.env`의 **`DCC_AUX`** |

- `DCC_AUX`에는 `/경로/aux_@.npz` 형식으로 지정한다. `@` 자리에 dev, valid가 들어가 `aux_dev.npz`, `aux_valid.npz`를 읽는다.
- 파일 형식은 키 `aux[ΣN×20]`, `label_files`, `n_utt`이고 행 순서는 결합 확률과 같다. 이전 기본 실행의 `aux/avg/`가 그대로 이 형식이다.
- **`--no-aux`인데 `DCC_AUX`가 비어 있거나 두 파일 중 하나라도 없으면 학습을 시작하기 전에 오류로 멈춘다.**
- 기본 실행인데 Qwen3-8B-Base가 없어도 시작 전에 오류로 멈춘다.

### 단계별 실행
`uv run --frozen python dcc_m4_pipeline.py <명령> -h`로 각 명령의 옵션을 볼 수 있다.

| 단계 | 명령 (`<o>` = 출력 폴더) | 시간 (A100 40GB, 2코어) |
|---|---|---|
| F1 | `f1 all --model-dir <klue> --out-dir <o>/f1` | 1시간 17분 |
| F2 | `f2 all --model <o>/f1/1_tapt/adapted_model --out-dir <o>/f2` | 40분 |
| F3b | `f3 --model <qwen17> --run-dir <o>/f3b` | 2.5~3시간 |
| AUX | `aux train --model <qwen8b> --seed {0,1} --run-dir <o>/aux/s{0,1}` → `aux avg --inputs <o>/aux/s0/ep2 <o>/aux/s1/ep2 --run-dir <o>/aux/avg` | 시드당 약 5시간 50분 |
| 결합 | `mix write --member F1=<o>/f1/4_export --member F2=<o>/f2/export --member F3=<o>/f3b --run-dir <o>/mix` | 수 초 |
| 정지 평가·모델 | `halt eval --probs <o>/mix --auxl <o>/aux/avg/aux_@.npz --run-dir <o>/halt` | 약 30분 |
| 정지 최종 모델만 | `halt train …` (같은 인자) | 약 10분 |

`halt`의 `--auxl`을 생략하면 `DCC_AUX`를 쓴다. AUX 파일이 없으면 오류로 멈춘다.

## 6. 산출물과 로그
```
<o>/pipeline.log           ★ 모든 단계의 사람용 로그를 시간순으로 한 파일에
<o>/runs.jsonl             단계별 시작·종료·상태·산출물 sha256
<o>/f1/1_tapt|2_full|3_prefix|4_export/  <o>/f2/train|export/  <o>/f3b/  <o>/aux/s0|s1|avg/  <o>/mix/  <o>/halt/
  각 단계 폴더: train.log(KST) · metrics.jsonl(step별 손실·lr·grad norm·GPU 메모리) · config.json · env.json(패키지·GPU·코드 sha256)
               · inputs.json(모델 rev·분할 sha256) · artifacts.json(산출 파일 sha256)
<o>/dcc_m4_pipeline.used.py · all.out   실행한 코드 사본과 전체 표준 출력
```

| 가중치 | 경로 |
|---|---|
| F1 | `f1/3_prefix/final.pt` |
| F2 | `f2/train/seed0.pt` |
| F3b | `f3b/lora_ep2/` (adapter와 `head.pt`) |
| AUX | `aux/s{0,1}/lora_ep2/` |
| **정지 분류기** | `halt/halt_model.joblib` (HGB 6개, 설정, 특징 정의) |

시점별 확률은 팀 공통 형식 `{label_files, n_utt, probs[ΣN×9] float16}`이다. 위치는 F1 `f1/4_export/{dev,val}.npz`, F2 `f2/export/`, F3b `f3b/`, 결합 `mix/`, AUX `aux/avg/aux_{dev,valid}.npz`다.

## 7. 기대 결과와 재현 수준
**원 실험 결과**
- dev OOF 4-2 **.5128**, Validation 4-2 **.5234** (F1 .6357 × E .8233, 평균 정지 10.35발화)
- 이때 AUX는 팀원이 같은 레시피로 학습한 출력이었다. 같은 레시피로 다시 학습한 AUX를 써도 4-2는 유의한 차이가 없었다(dev +.0002, Val −.0016).

**재현 수준**
- **같은 가중치·같은 입력이면 비트 단위로 같다.** 확률 추출, 결합, 정지 분류기 학습(입력이 같으면 HGB 결과까지)이 여기에 해당한다.
- **GPU 학습은 비트 단위로 같지 않다.** bf16과 cuDNN 비결정성 때문에 처음 1~2 step의 손실만 일치하고 이후 소수 셋째 자리 이하에서 벌어진다. 그래서 재학습 점수는 원 실험 근처에서 흔들린다. 동률 판단에서 쓴 기준으로는 차이 .003 이하가 seed·표본 흔들림 범위다.

## 8. 주의
- `config.env`가 `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`를 해제한다. NGC 컨테이너는 이 값을 켜 두는데, 켜진 채로 돌리면 fp32 행렬곱이 TF32가 되어 F2 인과성 검사(`check_stream`)가 1e-4대로 커지고 결과가 달라진다.
- 부분 GPU(fGPU) 환경에서는 transformers 5의 스레드 적재가 CUDA 초기화 오류를 낼 수 있다. 코드는 주 스레드에서 CUDA를 먼저 초기화해 이를 피한다.
- 원본 대비 차이는 gradient checkpointing을 쓰지 않은 것 하나다. 수학적으로 같고 VRAM만 더 쓴다.
- 학습 중 오류가 나도 끝난 단계의 산출물은 남는다. 위 단계별 명령으로 실패한 단계부터 이어서 실행하면 된다(같은 폴더에 다시 쓰려면 `--overwrite`).
