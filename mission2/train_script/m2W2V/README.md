# m2W2V: 신고자 / 119대원 음성 분류

한 발화의 음성만 사용하여 신고자(`speaker=1`)와 119대원(`speaker=0`)을 분류한다.

- 입력: `startAt`, `endAt`으로 자른 단일 발화 음성
- 출력: 발화별 `0` 또는 `1`
- 모델 입력에서 전사 `text`, 발화 순서, 앞뒤 화자 및 기타 annotation을 사용하지 않음
- Train으로 학습하고 Test를 validation처럼 사용하여 best epoch와 decision threshold 선정
- 평가 지표: Accuracy

## 모델

기본 설정은 [`model_lmft_0.14.pth`](https://huggingface.co/zl389/w2v-bert-2.0_SV)를 사용한다.

```text
fine-tuned W2V-BERT 2.0 encoder
  → 25개 Layer Adapter
  → Multi-scale Feature Aggregation
  → mask-aware Attentive Statistics Pooling
  → 256차원 embedding
  → 2-class role classifier
```

기존 SV checkpoint의 ArcFace 화자 분류기는 로딩하지 않는다. 기본 설정에서는 W2V-BERT encoder를 동결하고 Layer Adapter, pooling, bottleneck, role classifier를 학습한다.

## 기술 스택

| 구성요소 | 버전 |
|---|---:|
| Python | 3.11 |
| PyTorch / torchaudio | 2.7.1 |
| Transformers | 4.57.1 |
| Accelerate | 1.10.1 |
| Hydra Core | 1.3.2 |
| uv | lockfile 기반 |

PyTorch 2.7.1과 Transformers 4.57.1은 원본 W2V-BERT SV 저장소의 학습 환경 및 vendored Transformers 버전에 맞춰 선택했다.

## 데이터 구조

데이터는 Git에 포함하지 않는다. clone한 프로젝트에 다음 구조를 준비한다.

```text
data/
├── train/
│   ├── wav/
│   │   └── <call-id>.wav
│   └── label/
│       └── <call-id>.json
└── test/
    ├── wav/
    │   └── <call-id>.wav
    └── label/
        └── <call-id>.json
```

`raw` 폴더는 사용하지 않는다. WAV와 JSON의 stem은 같아야 한다.

JSON에서 사용하는 필드는 다음 세 개뿐이다.

```text
utterances[].startAt
utterances[].endAt
utterances[].speaker
```

## Ubuntu 22.04 / A100 설치

```bash
git clone <THIS_REPOSITORY_URL>
cd m2W2V

curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen

uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

첫 학습 시 다음 파일이 Hugging Face cache에 다운로드된다.

- `facebook/w2v-bert-2.0` config와 feature extractor
- `zl389/w2v-bert-2.0_SV/model_lmft_0.14.pth` 약 2.35GB

기본 실행에서는 LMFT 체크포인트가 Hugging Face cache에 자동 다운로드된다. 따라서 별도 파일을 준비하지 않았다면 `model.sv_checkpoint.path`를 지정하지 않는다.

체크포인트를 서버에 실제로 미리 내려받은 경우에만 존재하는 절대 경로를 지정한다.

```bash
test -f "$HOME/models/model_lmft_0.14.pth"
uv run train.py model.sv_checkpoint.path="$HOME/models/model_lmft_0.14.pth"
```

## 학습

```bash
uv run train.py
```

`data/train`과 `data/test`에 같은 WAV 파일명이 하나라도 존재하면 데이터 누수를 막기 위해 학습을 중단한다. 정상 데이터 기준 통화/발화 수는 다음과 같다.

| Split | 통화 | 발화 |
|---|---:|---:|
| Train | 29,200 | 889,358 |
| Test | 3,640 | 111,947 |

Train/Test 중복 통화를 확인하려면 먼저 dry-run을 실행한다.

```bash
uv run python scripts/remove_train_test_overlap.py
```

출력된 중복 수를 확인한 뒤 Train의 중복 파일을 백업 폴더로 이동한다. Test 파일은 변경하지 않는다.

```bash
uv run python scripts/remove_train_test_overlap.py --apply
```

이동된 파일과 복구용 `manifest.json`은 `data/overlap_backup/<timestamp>/`에 저장된다.

데이터 경로가 프로젝트 외부라면 Hydra override를 사용한다.

```bash
uv run train.py data.root=/datasets/m2w2v
```

A100 메모리에 맞춰 batch를 변경할 수 있다.

```bash
uv run train.py \
  training.per_device_train_batch_size=4 \
  training.per_device_eval_batch_size=8 \
  training.gradient_accumulation_steps=16
```

파이프라인 smoke test:

```bash
uv run train.py \
  data.max_train_samples=64 \
  data.max_eval_samples=64 \
  training.num_train_epochs=1 \
  training.per_device_train_batch_size=2 \
  training.per_device_eval_batch_size=2 \
  training.report_to=[]
```

## Best epoch와 threshold

매 epoch마다 Test 전체를 평가한다.

1. class-1 softmax probability를 계산한다.
2. Test Accuracy가 최대가 되는 threshold를 계산한다.
3. 해당 threshold의 Accuracy로 best epoch를 선정한다.
4. 학습 종료 후 best epoch weight를 로드한다.
5. best model과 선택된 threshold를 `best_model/`에 저장한다.

이는 Test를 사실상 validation set으로 사용하라는 현재 프로젝트 정책에 따른다.

## 출력 구조

Hydra가 실행별 폴더를 만들고 설정, 로그, checkpoint, 결과를 한곳에 보관한다.

```text
output/YYYY-MM-DD/HH-MM-SS/
├── .hydra/
│   ├── config.yaml
│   ├── hydra.yaml
│   └── overrides.yaml
├── logs/
├── checkpoints/
│   └── checkpoint-*/
├── best_model/
│   ├── config.json
│   ├── model.safetensors
│   ├── preprocessor_config.json
│   └── threshold.json
├── resolved_config.yaml
├── trainer_state.json
└── training_summary.json
```

TensorBoard:

```bash
uv run tensorboard --logdir output
```

Trainer의 `loss`, `grad_norm`, `learning_rate`, `epoch`, epoch별 Test 평가 metric 및 최종 선택된 threshold/metric은 콘솔뿐 아니라 실행 폴더의 `train.log`에도 기록된다.

## 평가

```bash
uv run test.py --checkpoint output/2026-01-01/12-00-00/best_model
```

외부 데이터 경로:

```bash
uv run test.py \
  --checkpoint output/2026-01-01/12-00-00/best_model \
  data.root=/datasets/m2w2v
```

평가 결과는 checkpoint가 속한 실행 폴더에 저장된다.

```text
test_metrics.json
test_predictions.csv
```

CSV 형식:

```text
audio_file,startAt,endAt,speaker
```

## 주요 설정

```text
configs/
├── train.yaml
├── test.yaml
├── data/default.yaml
├── model/w2v_bert_sv.yaml
└── training/a100.yaml
```

범용 `facebook/w2v-bert-2.0` weight에서 시작하려면 다음과 같이 실행한다. 이 경우 Layer Adapter와 pooling은 random initialization이다.

```bash
uv run train.py model.initialization=facebook
```

encoder 전체 미세조정은 A100 40GB 전용 preset을 사용한다. 이 설정은 LMFT backbone을 포함한 전체 `586,686,146`개 파라미터를 학습하며, BF16과 gradient checkpointing을 사용한다.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run train.py \
  --config-name=train_full_finetune_a100_40gb \
  model.sv_checkpoint.path="$HOME/jinsu/models/model_lmft_0.14.pth"
```

전용 preset은 실제 train batch `8`, gradient accumulation `8`로 기존과 동일한 유효 batch `64`를 유지한다. Eval batch는 `64`, DataLoader worker는 서버의 CPU 2코어에 맞춰 `2`로 설정한다.

파라미터, gradient, AdamW state, activation 및 CUDA workspace를 합친 예상 peak VRAM은 약 `18-28 GiB`이다. 가변 길이 batch 구성에 따라 달라지므로 첫 optimizer step 이후와 첫 평가 시점의 실제 peak를 확인해야 한다.

OOM이면 유효 batch를 유지하면서 다음 override를 적용한다.

```bash
training.per_device_train_batch_size=4 \
training.gradient_accumulation_steps=16 \
training.per_device_eval_batch_size=32
```

peak VRAM이 25 GiB 미만이면 다음 조합을 시험할 수 있다.

```bash
training.per_device_train_batch_size=16 \
training.gradient_accumulation_steps=4
```

## 개발 검증

```bash
uv run pytest
uv run ruff check .
```

## 라이선스 주의

`facebook/w2v-bert-2.0` 모델 카드는 MIT 라이선스지만, 사용한 SV 코드/체크포인트 저장소는 CC BY-NC-SA 4.0으로 배포된다. 상업적 사용 전 원본 라이선스를 확인해야 한다.
