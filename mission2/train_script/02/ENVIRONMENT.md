# WavLM-rich + LightGBM 재학습 — 실행 환경 기록

- 실행: `notebooks/02_train_wavlm_rich_lgbm.ipynb` 코드 셀을 순서대로 스크립트로 실행 (`runs/run_02_rich.py`, nohup)
- 기간: 2026-10-14 01:09 → 04:56 KST (2026-10-13 16:09 → 19:56 UTC)
- 출력: `runs/rich_660hz/model/` (`joint_checkpoint.pt`, `lightgbm.txt`, `base/`, `manifest.json`)
- 수집 시점: 2026-10-14 07:00 KST (실행에 쓴 venv와 서버에서 직접 조회)

## 1. 하드웨어 (서버)

| 항목 | 값 |
|---|---|
| GPU | NVIDIA A100 80GB PCIe × 1 (81,920 MiB, compute capability 8.0, 108 SMs, 전력 한도 300 W, PCIe Gen4) |
| GPU UUID | GPU-3ec40397-998b-6d37-5320-05290b817dc9 |
| CPU | Intel Xeon Gold 6334 @ 3.60 GHz (호스트: 2 소켓 × 8코어 × 2스레드 = 32 논리 CPU) |
| 컨테이너 할당 CPU | **4개** (cpuset 9,11,13,15) |
| 메모리 | 컨테이너 한도 **96 GiB** (cgroup memory.max 103,079,215,104 B); 호스트 503 GiB |
| 저장소 | 데이터·출력: NAS (NFS v3, 20 TB); 로컬 `<WORK>` 49 GB (세션 종료 시 삭제) |

## 2. 소프트웨어 (서버)

| 항목 | 값 |
|---|---|
| OS | Ubuntu 24.04.4 LTS, kernel 5.15.0-170-generic, glibc 2.39 (컨테이너, Backend.AI) |
| NVIDIA 드라이버 | 580.159.03 (드라이버가 지원하는 CUDA 13.2) |
| CUDA toolkit (nvcc) | 13.2 (V13.2.51) — LightGBM CUDA 빌드에만 사용 |
| cmake | 3.31.6 |

## 3. 학습 파이썬 환경 (venv)

| 항목 | 값 |
|---|---|
| Python | **3.11.15** (uv 관리 venv) |
| PyTorch | **2.7.1+cu126** (CUDA runtime 12.6, cuDNN 9.5.1 (90501), NCCL 2.26.2) |
| transformers | **4.57.1** |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| huggingface-hub | 0.35.3 |
| safetensors | 0.6.2 |
| tokenizers | 0.22.2 |
| accelerate | 1.10.1 |
| soundfile | 0.13.1 |
| LightGBM | **4.6.0 CUDA 빌드** (`device_type="cuda"`로 학습). 소스 4.6.0을 CUDA 13.2 / sm_80 대상으로 빌드 (CMake의 `CUDA_ARCHS`를 80만 남기도록 패치; 원본 학습과 같은 빌드의 `lib_lightgbm.so`) |

전체 패키지 목록(69개): `requirements_frozen_env_a.txt`

## 4. 베이스 가중치

| 모델 | 출처 | 검증 |
|---|---|---|
| WavLM-Large | `microsoft/wavlm-large` @ revision `c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c` (HF에서 다운로드) | config `a3d8fe83…`, preprocessor `60ca5a31…`, pytorch_model.bin `fdee460e…` (SHA-256 일치) |

## 5. 학습 설정 (이 실행)

| 항목 | 이 실행 | 원본 레시피 |
|---|---|---|
| 데이터 | Training 29,200통화 / 889,358발화 (전체) | 동일 |
| seed | 42 | 동일 |
| 배치 | **64 × accum 1** (13,906 optimizer step) | 16 × accum 4 (13,899 step) |
| gradient checkpointing | **OFF** | ON |
| optimizer | AdamW, backbone lr 1e-5 / heads lr 1e-3, wd 1e-2, grad clip 1.0, 스케줄 없음 | 동일 |
| 정밀도 | bf16 autocast | 동일 |
| 입력 | 발화 앞 4 s, 8 kHz → 16 kHz | 동일 |
| 추출 | 6,656-D, batch 16, bf16 | 동일 |
| LightGBM | 400 trees, lr 0.05, leaves 31, ff 0.8, λ 1.0, seed 42, CUDA | 동일 |

## 6. 소요 시간 (실측)

| 단계 | 시간 (KST) | 소요 | 처리량 |
|---|---|---|---|
| 660 Hz tone records | 00:55 (첫 실행에서 계산, 이후 재사용) | 약 2분 | — |
| WavLM-Large joint 학습 | 01:09 → 03:22 | 7,948 s (2.2 h) | 111.9 rows/s |
| 6,656-D 임베딩 추출 | 03:22 → 04:31 | 4,141 s (1.15 h) | 약 215 rows/s |
| LightGBM 행렬 구성 | 04:31 → 04:32 | 86 s | 889,358 × 6,662 |
| LightGBM 학습 (CUDA) | 04:32 → 04:56 | 1,428 s | train acc 0.938 |
| 저장·로드 검증 | 04:56 | — | state_dict 748 keys, 64행 acc 0.9375 |
| **합계** | | **약 3.8 h** | |

## 7. 검증 결과 (주최측 Validation 3,640통화 / 111,947발화, 제출 추론 코드)

rich만 재학습 가중치로 교체하고 w2v·Whisper는 원본 가중치:

| | 원본 | 재학습 rich |
|---|---|---|
| rich 단독 | 92.95 % | 92.90 % |
| V0 | 93.52 % | 93.50 % |
| 최종 (0.63·V0 + 0.37·Whisper) | 93.6908 % (104,884) | 93.6765 % (104,868) |
