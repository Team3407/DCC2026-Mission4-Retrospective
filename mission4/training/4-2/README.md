# Mission 4-2 학습 기록

제출 체크포인트 `최종 제출/checkpoints/dcc_m4_4-2.ckpt`를 만든 **학습 코드와 학습 로그**다. 가중치·확률 파일은 넣지 않았다.

| 결과 (실행 `20261123_0041`) | dev OOF 4-2 | Validation 4-2 | Macro-F1 | 조기판단력 | 평균 정지 |
|---|---|---|---|---|---|
| 앞단 3모델 + 생존분석 + 정지 분류기 | 0.5091 | **0.5203** | .6321 | .8231 | 10.37발화 |

Validation은 학습과 모델·무게·설정 선택에 쓰지 않았고, 모든 선택이 끝난 뒤 1회 평가만 했다(선택은 dev 2,916통화 기준).

## 폴더
```
4-2/
  training.ipynb            ★ 단계별 명령 + 실제 학습 로그(셀 출력). RUN = True면 재학습
  code/                     앞단·결합·정지 분류기 학습 코드 (재현 프로젝트)
    dcc_m4_pipeline.py        학습 코드 전부 (하위 명령 f1 / f2 / f3 / aux / mix / halt / all)
    config.env                경로 설정 한 곳 (데이터·모델·출력·AUX 출력)
    run_all.sh                전체 실행 (기본: 생존분석까지 학습 / --no-aux: 기존 생존분석 출력 사용)
    download_models.py        공개 모델 고정 커밋 다운로드 + sha256 기록
    pyproject.toml · uv.lock · requirements.txt · .python-version   학습 환경 (Python 3.12, torch 2.11 cu128)
    splits/fit.txt · dev.txt  학습 26,284 / dev 2,916 통화 목록 (Training 폴더만)
    README_재현프로젝트.md     설치·데이터 배치·단계별 명령·시간·산출물 상세
  aux_생존분석/              생존분석(Qwen3-8B LoRA seed 0·1) — 팀원 학습
    code/m4_llm_stream.py     학습 코드 (출력 46 = 증상 9 + rem 1 + 이산 위험률 36)
    code/m4_avg_aux.py        두 seed 출력 평균 → 정지 특징 20열
    code/m4_format.py · m4_metrics.py   위 코드가 쓰는 팀 공용 데이터·지표 모듈
    logs/qwen8b_remhaz_s{0,1}.log       학습 로그 (400통화마다 손실, 에폭별 dev 점수, 스트리밍 누수 검사)
  logs/run_20261123_0041/   이번 학습 실행의 로그 전부
    pipeline.log              ★ 모든 단계 로그를 시간순으로
    runs.jsonl                단계별 시작·종료·상태·산출물 sha256
    all.out                   전체 표준 출력
    f1/{1_tapt,2_full,3_prefix,4_export}/ · f2/{train,export}/ · f3b/ · mix/ · halt/
      train.log · metrics.jsonl(step별 손실·lr·grad norm·GPU 메모리) · config.json · env.json · inputs.json · artifacts.json
  make_checkpoint/          ★ 제출 체크포인트 생성 코드
    make_4-2_ckpt.sh          학습 산출물 → dcc_m4_4-2.ckpt (명령 두 줄)
    build_submit_ckpt.py      bundle(가중치 묶기) · pack(Qwen 본체 sha256 대조 + 8B NF4 변환 + tar)
```

## 학습 순서와 시간 (A100 40GB, `run_all.sh --no-aux`)
| 단계 | 내용 | 시간 | 최종 가중치 |
|---|---|---|---|
| F1 | KLUE RoBERTa-large: TAPT → 통화 전체 SAM → 접두 SAM → 확률 추출 | 46분 | `f1/3_prefix/final.pt` |
| F2 | F1 TAPT 인코더 + 블록 인과 + LAAT | 22분 | `f2/train/seed0.pt` |
| F3b | Qwen3-1.7B-Base + LoRA r16, 지시문 + 발화 스트리밍, 2 epoch | 3시간 4분 | `f3b/lora_ep2/` |
| 생존분석 | Qwen3-8B-Base NF4 + LoRA r16, seed 0·1, 2 epoch (팀원 학습, 기본 실행이면 여기서 학습) | 시드당 약 6시간 | `qwen8b-remhaz{,-s1}-ep2/` |
| 결합 | 확률 가중 평균 .5 / .2 / .3 (dev OOF 후보 12개 중 1위) | 수 초 | — |
| 정지 분류기 | HGB 6개, 정책 반복 3회, dev 5-fold OOF + dev 전체 최종 모델 | 28분 | `halt/halt_model.joblib` |

학습 VRAM 최대: F1 SAM 13.8 GiB, 생존분석 26.2 GiB(기본 실행 시).

## 재학습
```bash
cd code
vi config.env                         # DCC_DATA_ROOT, DCC_MODELS_ROOT, DCC_OUT_ROOT, (--no-aux면) DCC_AUX
uv sync --frozen                      # 또는 pip install -r requirements.txt
uv run --frozen python download_models.py
./run_all.sh --no-aux                 # 이번 실행과 같은 방식 (약 5시간). 생존분석까지 학습하려면 ./run_all.sh (약 17시간)
```
### 생존분석(AUX) 학습 — `aux_생존분석/code/`
- **환경:** 위 `code/` 학습 환경을 그대로 쓴다(torch 2.11 cu128, transformers 5.22.1, peft 0.21.3, bitsandbytes 0.50.2). 별도 설치 없음.
- **경로:** `m4_llm_stream.py` 26행 `ROOT`와 그 아래 데이터·분할·출력 경로를 환경에 맞게 바꾼다(`../경로_정리.md`의 "4-2 생존분석" 표). 공용 모듈 `m4_format.py`, `m4_metrics.py`는 같은 폴더에 있다.
- **GPU:** A100 40GB 기준 seed당 약 6시간, VRAM 최대 약 27 GiB.
```bash
cd aux_생존분석/code
uv run --project ../../code python m4_llm_stream.py --model $DCC_MODELS_ROOT/Qwen__Qwen3-8B-Base \
    --epochs 2 --jacc_w 1 --bce_w 0.3 --rem_w 0.5 --haz_w 0.5 --tag qwen8b-remhaz              # seed 0
uv run --project ../../code python m4_llm_stream.py --model $DCC_MODELS_ROOT/Qwen__Qwen3-8B-Base \
    --epochs 2 --jacc_w 1 --bce_w 0.3 --rem_w 0.5 --haz_w 0.5 --seed 1 --tag qwen8b-remhaz-s1  # seed 1
uv run --project ../../code python m4_avg_aux.py <aux 출력 폴더> \
    <ROOT>/outputs/m4/ledger/qwen8b-remhaz-ep2/aux_@.npz <ROOT>/outputs/m4/ledger/qwen8b-remhaz-s1-ep2/aux_@.npz   # → aux_dev.npz, aux_valid.npz (= DCC_AUX)
```
같은 레시피가 `code/dcc_m4_pipeline.py aux train|avg`에도 들어 있어, `./run_all.sh`(기본 실행)는 생존분석까지 한 번에 학습한다.

GPU 학습은 bf16·cuDNN 비결정성 때문에 비트 단위로 같지 않다. 재학습 점수는 이번 결과 근처에서 흔들린다(차이 .003 이하는 seed 흔들림 범위). 같은 가중치·같은 입력이면 확률 추출·결합·정지 분류기 학습은 비트 단위로 같다.

## 제출 체크포인트 만들기
```bash
RUN=<출력>/20261123_0041 AUX0=<qwen8b-remhaz-ep2> AUX1=<qwen8b-remhaz-s1-ep2> MODELS=$DCC_MODELS_ROOT \
    make_checkpoint/make_4-2_ckpt.sh
```
- 결과: `최종 제출/checkpoints/dcc_m4_4-2.ckpt` (10.63 GiB, sha256 `84a44d54d59264a050450a82108331ce71c32ab7985b9bf53f642e4682188727`)
- 안: `bundle.pt`(F1·F2 전체, F3b·생존분석 LoRA와 head, 정지 분류기, 결합 무게, 토크나이저) + Qwen3-1.7B-Base 원본 + Qwen3-8B-Base NF4 변환본(실행 시 양자화와 텐서 1,658개 비트 단위 동일 확인).
- 공개 모델 파일은 sha256이 학습 때 기록(`_MANIFEST.json`)과 같을 때만 묶는다.
