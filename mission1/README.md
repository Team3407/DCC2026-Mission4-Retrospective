# Mission 1 — Portable retraining / inference

## 노트북 한 번 모두 실행
0. 노트북 커널 환경(학습 패키지는 노트북이 run 폴더 안 venv 두 개에 따로 설치):
   `conda create -n m1-train -c conda-forge python=3.10.12 jupyterlab ipykernel` → `conda activate m1-train` → `jupyter lab`
1. mission1_training.ipynb를 엽니다. 노트북만 복사해도 학습 보조 코드·split/protocol이 내장되어 복원됩니다.
2. 첫 설정 셀의 TRAIN_AUDIO / TRAIN_LABEL을 Training WAV/JSON이 직접 들어 있는 폴더로 지정합니다.
3. Jupyter의 모두 실행(Run All)을 실행합니다.

현재 머신의 새 m1_training_runs/<run_id> 안에서 다음을 순차 처리합니다.
- 필요한 학습 가상환경 두 개 생성/패키지 설치
- 공개 WavLM 초기 모델의 고정 revision, 공개 TitaNet 초기 모델 준비 (이미 가진 파일 경로도 가능)
- 고정 Training29,200 ID/허용 스키마/입력 SHA 검사 및 input_closure.json 자동 생성
- WavLM → 660Hz 마스킹 제거 WavLM → TitaNet 합성 benchmark → fresh GPU 선택 후 TitaNet 학습
- 완료 보고서 확인 → CPU export → 추론용 checkpoint.pt 생성

학습 중 stdout/loss/progress가 노트북 셀 출력으로 남으며 tmp/*.run.log 및 new_run/에 별도 보존됩니다.
노트북 실행 후 저장해 학습 로그 포함 ipynb로 제출하세요. 처음 제공하는 파일에는 이전 중지된 P100 실행 로그를 참고로만 넣었습니다.
새 환경용 코드를 새로 전체 학습한 것처럼 표시하지 않습니다.

## 실행 조건
Linux, Python3.10–3.12, NVIDIA CUDA11.8 호환 GPU, 사용 가능 RAM16GiB 이상.
학습 레시피는 gradient accumulation·gradient checkpointing 없이 WavLM batch16, TitaNet batch8입니다.
유휴 GPU 여유 VRAM을 WavLM 단계 12GiB, TitaNet 단계 21GiB(60초 입력 batch8 peak 약 18GiB) 이상으로 확인하므로 24GB GPU가 필요합니다.
환경/체크포인트용 디스크 최소20GiB, 다른 파일시스템에서 Training을 복사할 경우 데이터 크기만큼 추가 공간이 필요합니다.
최초 pip 설치 및 공개 모델 다운로드에 인터넷이 필요합니다. 실제 Training 데이터는 사용자가 제공해야 합니다.
기존 서버의 /workspace 경로, 사전 venv, input_closure.json, 기존 stage는 필요하지 않습니다.
재실행은 새 run ID로 새 출력 폴더를 만듭니다. 이전 학습과 현재 제출 가중치는 덮어쓰지 않습니다.

## 추론은 별도
추론 환경에서 requirements.txt를 설치하고 노트북이 만든 checkpoint.pt를 지정합니다.

```bash
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python inference.py --audio_dir {wav_folder} --label_dir {json_folder} --ckpt_path {run_folder}/checkpoint.pt --output ./outputs/mission1.csv
```

inference.py는 재학습/다운로드를 수행하지 않습니다. M1 CSV는 audio file name,gender 두 열(M/F)이며 WAV당 한 행입니다.
전처리/모델추론/확률결합/후처리를 한 명령으로 수행하고 출력 부모 폴더를 생성합니다. batch8/threshold0.5 고정.
새 학습 가중치의 공식 정확도는 별도 평가가 필요하며 이전 가중치의 점수를 그대로 적용하지 않습니다.

## 포함/검증
가중치를 제외한 inference.py, 모델 .py, 주석 포함 학습 ipynb, requirements 및 portable helper를 포함합니다.
원본 봉인학습코드는 notebook에 내장하며 SHA를 보존했습니다. CPU 형태/직렬화 검사와 notebook 문법/구조 검증을 수행했습니다.
2026-10-14 새 Python 3.10 venv에 위 requirements를 설치하고 RTX 4090에서 실제 Validation 4통화를 추론했습니다.
CSV 4행의 파일명·순서·M/F 값과 헤더를 확인했습니다. 전체 Validation 채점이나 GPU 전체 학습 완주 검증은 수행하지 않았습니다.
기존 서버 재학습은 중지된 상태를 유지했고 이번 패키징에서 다시 기동하지 않았습니다.
