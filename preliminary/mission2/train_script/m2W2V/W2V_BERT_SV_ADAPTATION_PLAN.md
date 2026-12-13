# W2V-BERT 2.0 SV 역할 분류 적용 계획

## 1. 문서 목적

이 문서는 [`ZXHY-82/w2v-BERT-2.0_SV`](https://github.com/ZXHY-82/w2v-BERT-2.0_SV)의 기존 화자 검증(Speaker Verification, SV) 파이프라인을 설명하고, 현재 과제인 **신고자(`speaker=1`) / 119대원(`speaker=0`) 발화 분류**에 적용하기 위해 바꿀 부분만 표시한다.

표기 규칙은 다음과 같다.

- 별도 표기가 없는 내용: 기존 저장소의 동작을 유지하거나 그대로 재사용하는 부분
- **[변경]**: 기존 구현을 수정하는 부분
- **[추가]**: 현재 과제를 위해 새로 만드는 부분
- **[제외]**: 기존 파이프라인에서 사용하지 않는 부분

관련 자료:

- 원본 코드: <https://github.com/ZXHY-82/w2v-BERT-2.0_SV>
- 논문: <https://arxiv.org/abs/2510.04213>
- 기본 모델: <https://huggingface.co/facebook/w2v-bert-2.0>
- 공개 SV 체크포인트: <https://huggingface.co/zl389/w2v-bert-2.0_SV>

---

## 2. 문제 정의

입력은 통화 전체가 아니라 JSON annotation의 `startAt`, `endAt`으로 잘라낸 단일 발화 음성이다.

```text
입력: audio file + startAt + endAt
출력: speaker ∈ {0, 1}

speaker=0: 119대원
speaker=1: 신고자
평가 지표: 발화 단위 Accuracy
```

모델 입력에는 음성만 사용한다. 전사 `text`, 발화 순서, 앞뒤 화자, 기타 annotation은 특징으로 사용하지 않는다.

현재 확인한 데이터 특성은 다음과 같다.

| 구분 | 통화 수 | 발화 수 | 원본 음성 | 총 발화 시간 |
|---|---:|---:|---|---:|
| Train | 29,200 | 889,358 | 8 kHz mono PCM | 약 488시간 |
| Test | 3,640 | 111,947 | 8 kHz mono PCM | 약 61시간 |

Train 발화 중 65.2%가 2초 미만이고 80.7%가 3초 미만이다. 발화 길이 중앙값은 약 1.44초다.

---

## 3. 전체 파이프라인 비교

### 3.1 기존 SV 파이프라인

```text
VoxCeleb 계열 wav
  → spk2utt 파일 로딩
  → 16 kHz 변환
  → 2~3초 random crop / 짧으면 반복
  → MUSAN/RIR/speed perturbation
  → W2V-BERT 2.0 (24 Conformer layers)
  → Layer Adapter + MFA + Attentive Statistics Pooling
  → 256차원 speaker embedding
  → ArcFace 다중 화자 분류
  → VoxCeleb trial pair cosine score
  → EER 평가
```

학습은 다음 3단계로 구성된다.

1. W2V-BERT 본체를 동결하고 LoRA, Layer Adapter, pooling, speaker classifier를 학습한다.
2. LoRA를 병합한 뒤 W2V-BERT 본체까지 공동 미세조정한다.
3. 5~6초 입력과 큰 ArcFace margin을 사용하는 LMFT를 수행한다.

구조적 pruning 파이프라인은 별도 teacher-student distillation 단계로 제공된다.

### 3.2 적용 후 역할 분류 파이프라인

```text
통화 wav + 발화 JSON
  → **[변경] startAt/endAt 기반 발화 manifest 및 구간 로딩**
  → 16 kHz 변환
  → **[변경] 실제 짧은 발화를 보존하는 duration bucket + mask padding**
  → **[변경] 역할 라벨을 유지하는 선택적 audio augmentation**
  → W2V-BERT 2.0 (24 Conformer layers)
  → Layer Adapter + MFA + Attentive Statistics Pooling
  → 256차원 speaker embedding
  → **[변경] ArcFace 다중 화자 분류기 대신 2-class role classifier**
  → **[변경] 발화별 0/1 예측**
  → **[변경] Accuracy 및 최종 CSV 생성**
```

---

## 4. 데이터 파이프라인

### 4.1 기존 동작

`deeplab.utils.corpus.load_audio_corpus()`는 다음 형식의 `*.spk2utt` 파일을 읽는다.

```text
speaker_id<TAB>wav_path
```

`Train_Dataset`은 화자별 wav 목록을 만들고 각 화자를 정수 class ID로 변환한다. 학습 시 전체 wav를 읽은 뒤 설정된 길이로 random crop한다.

### 4.2 역할 분류용 manifest

> **[변경]** `spk2utt` 입력을 사용하지 않고 Train/Test JSON에서 허용된 필드만 추출한 발화 manifest를 사용한다.

manifest 형식:

```text
audio_file,startAt,endAt,speaker
651e..._20220101.wav,348,1765,0
651e..._20220101.wav,2032,6562,1
```

- `text`는 manifest에 기록하지 않는다.
- `id`, `recordId`, 발화 순번 등은 모델 특징으로 전달하지 않는다.
- `speaker`는 Train loss 계산과 최종 Test 평가에만 사용한다.
- 최종 제출 CSV는 manifest 순서를 보존한다.

> **[추가]** `recipes/DeepASV/local/prepare_role_manifest.py`를 만들어 다음 파일을 생성한다.

```text
data/manifests/train.csv
data/manifests/test.csv
```

### 4.3 발화 구간 로딩

기존 코드는 wav 전체를 읽는다.

> **[변경]** `audio_file`을 열고 `startAt`, `endAt`에 해당하는 frame만 읽는다.

```text
start_frame = round(startAt_ms * 8000 / 1000)
end_frame   = round(endAt_ms   * 8000 / 1000)
```

추출한 mono waveform은 8 kHz에서 16 kHz로 변환한다. 구간 경계는 리샘플링 전 원본 8 kHz 기준으로 계산하여 annotation과의 시간 오차를 방지한다.

> **[추가]** 잘못된 구간을 조기에 탐지하는 검증을 수행한다.

- `startAt >= 0`
- `endAt > startAt`
- `endAt`이 wav 길이를 크게 초과하지 않는지 확인
- 출력 waveform이 비어 있지 않은지 확인
- Train/Test wav와 label 파일이 일대일로 대응하는지 확인

### 4.4 짧은 발화 처리

기존 `truncate_audio_random()`은 목표 길이보다 짧은 음성을 자기 자신과 반복 연결한다. 기존 Stage 1은 2~3초, Stage 3은 5~6초를 사용한다.

> **[변경]** 짧은 발화를 2~6초까지 반복하지 않는다. 실제 길이를 최대한 보존하고 길이가 비슷한 샘플끼리 batch를 구성한다.

권장 duration bucket:

```text
0.09~0.50초
0.50~1.00초
1.00~1.50초
1.50~2.00초
2.00~3.00초
3.00초 이상
```

- 3초보다 긴 발화는 학습 시 최대 3초 random crop을 허용한다.
- 3초 이하는 원본 길이를 유지한다.
- batch 내부에서만 zero padding한다.
- padding 위치가 pooling 결과에 반영되지 않도록 attention mask를 전달한다.

> **[변경]** 기존 `forward_w2v_bert()`의 `padding=False`, `return_attention_mask=False` 동작을 mask-aware batch 처리로 바꾼다.

```text
feature_extractor(..., padding=True, return_attention_mask=True)
Wav2Vec2BertModel(..., attention_mask=..., output_hidden_states=True)
masked attentive statistics pooling
```

### 4.5 augmentation

기존 코드는 MUSAN noise, RIR reverberation, 0.9/1.1 speed perturbation을 사용한다. 화자 검증에서는 speed가 변한 음성을 새로운 화자 class로 취급한다.

> **[변경]** speed perturbation을 적용하더라도 역할 라벨은 바꾸지 않는다.

```text
원본 speaker=0 → speed 0.9/1.1 후에도 0
원본 speaker=1 → speed 0.9/1.1 후에도 1
```

> **[변경]** 첫 기준 모델에서는 augmentation을 끈다. LoRA/Adapter 학습 단계에서만 noise 또는 reverberation을 낮은 확률로 선택 적용한다.

> **[변경]** `data_aug=false`이면 MUSAN/RIRS 디렉터리를 로딩하지 않도록 Dataset 초기화를 수정한다. 현재 원본 구현은 augmentation 사용 여부와 관계없이 해당 경로를 읽는다.

---

## 5. 모델 구조

### 5.1 기존 구조

```text
W2V-BERT 2.0
  - 24 Conformer layers
  - hidden size 1024

각 layer hidden state
  → Layer Adapter (1024 → 128 → 128)
  → 25개 hidden state 연결
  → Attentive Statistics Pooling
  → Linear bottleneck
  → 256차원 embedding
  → ArcFace(out_features=화자 수)
```

### 5.2 초기 체크포인트

원본 파이프라인은 Meta의 `facebook/w2v-bert-2.0`에서 시작하여 VoxCeleb 계열 화자 검증 학습을 수행한다.

> **[변경]** 처음부터 SV 3단계를 다시 학습하지 않고 공개된 `model_lmft_0.14.pth`의 `spk_model` 가중치를 초기값으로 사용한다.

- W2V-BERT encoder 가중치 재사용
- Layer Adapter 가중치 재사용
- MFA/pooling/bottleneck 가중치 재사용
- 기존 ArcFace classifier 가중치는 로딩하지 않음

이렇게 하면 단일 A100에서 VoxCeleb 화자검증 학습 전체를 재현하지 않고, 이미 학습된 256차원 speaker embedding을 현재 역할 분류에 맞게 전이할 수 있다.

### 5.3 역할 분류 head

기존 ArcFace는 수천~수만 명의 화자 ID를 예측한다.

> **[변경]** ArcFace를 다음 이진 분류 head로 교체한다.

```text
256-d embedding
  → Linear(256, 128)
  → LayerNorm(128)
  → GELU
  → Dropout(0.2)
  → Linear(128, 2)
```

출력 index는 반드시 다음 의미를 가진다.

```text
logits[:, 0] = 119대원
logits[:, 1] = 신고자
```

> **[추가]** `recipes/DeepASV/local/role_classifier.py`에 `RoleClassifier`를 구현한다. 기존 trainer 호출 형태를 최소한으로 바꾸기 위해 `forward(input, label=None)` 인터페이스를 제공한다.

### 5.4 loss

기존 trainer도 ArcFace logits에 cross entropy를 사용한다.

```text
loss = cross_entropy(logits, speaker_label)
```

> **[변경]** loss 함수 자체는 cross entropy를 유지하되 target의 의미를 화자 ID가 아니라 역할 `0/1`로 바꾼다. 현재 클래스 비율이 약 48:52이므로 최초 학습에서는 class weight를 사용하지 않는다.

---

## 6. 학습 단계

### 6.1 기존 Stage 1: PTM freeze training

- W2V-BERT 원본 파라미터 동결
- query/value에 LoRA 적용
- Layer Adapter, MFA pooling, bottleneck, ArcFace 학습
- 2~3초 입력
- speed perturbation, MUSAN, RIR 적용
- 15 epochs

> **[변경] Stage 1: frozen SV embedding baseline**
>
> - `model_lmft_0.14.pth`의 전체 `spk_model`을 동결한다.
> - 새 `RoleClassifier`만 학습한다.
> - 전체 Train 889,358개 발화의 256차원 embedding을 한 번 추출하여 캐시한다.
> - 캐시된 embedding으로 role head를 학습한다.
> - 기본 epoch는 10으로 고정하고 last checkpoint를 사용한다.
> - 별도의 validation split이나 Test 기반 early stopping은 사용하지 않는다.

예상 캐시 크기:

```text
889,358 × 256 × float32 ≈ 0.85 GiB
```

Stage 1은 모델 구조와 데이터 파이프라인의 정상 동작을 확인하는 기준 결과다.

### 6.2 기존 Stage 2: joint fine-tuning

- Stage 1 LoRA를 W2V-BERT에 병합
- W2V-BERT 전체 encoder unfreeze
- learning rate `1e-5`
- 2~3초 입력과 augmentation 유지
- 4 epochs

> **[변경] Stage 2: adapter/pooling role fine-tuning**
>
> - W2V-BERT 24개 Conformer layer는 계속 동결한다.
> - Layer Adapter, MFA pooling, bottleneck, `RoleClassifier`만 학습한다.
> - cached embedding을 사용하지 않고 waveform부터 end-to-end forward한다.
> - BF16 AMP를 사용한다.
> - 3 epochs의 고정 schedule을 사용한다.
> - 역할 head와 adapter 계열에 서로 다른 learning rate를 적용한다.

초기 하이퍼파라미터:

```yaml
encoder_frozen: true
train_layer_adapter: true
train_pooling: true
train_bottleneck: true
train_role_classifier: true

adapter_lr: 1.0e-5
role_classifier_lr: 1.0e-4
weight_decay: 1.0e-4
num_epochs: 3
use_amp: true
dtype: bfloat16
micro_batch_size: 8
gradient_accumulation: 8
```

micro-batch 크기는 A100 40GB에서 실제 peak memory를 측정한 뒤 8부터 위아래로 조정한다. effective batch는 gradient accumulation으로 확보한다.

### 6.3 기존 Stage 3: LMFT

- W2V-BERT 전체 미세조정
- 5~6초 입력
- augmentation 중단
- ArcFace margin을 0.5로 증가
- 2 epochs

> **[제외]** 5~6초 LMFT는 기본 파이프라인에서 수행하지 않는다. 현재 발화의 96.4%가 6초 미만이어서 대부분의 입력을 반복해야 하고, 역할 분류에는 ArcFace large-margin 전략이 직접 필요하지 않다.

> **[추가] 선택적 Stage 3**
>
> Stage 2 결과 이후에도 사전에 정한 실험 계획상 encoder 적응이 필요할 경우에만 W2V-BERT 상위 4개 Conformer layer를 1 epoch 미세조정한다.
>
> ```yaml
> unfreeze_top_layers: 4
> encoder_lr: 1.0e-6
> adapter_lr: 5.0e-6
> role_classifier_lr: 5.0e-5
> num_epochs: 1
> micro_batch_size: 1~4
> gradient_checkpointing: true
> ```
>
> 전체 24개 layer unfreeze는 단일 A100에서 가능하더라도 학습 비용과 과적합 위험이 크므로 기본 선택으로 두지 않는다.

### 6.4 기존 pruning 단계

기존 저장소는 teacher-student distillation과 Hard Concrete gate를 이용해 W2V-BERT 파라미터를 약 80% pruning하는 별도 파이프라인을 제공한다.

> **[제외]** 현재 목표는 서버 학습 및 발화 분류 정확도이므로 pruning 학습은 수행하지 않는다. 정확도가 확보된 뒤 배포 모델 크기나 추론 속도가 별도 요구사항이 될 때만 검토한다.

---

## 7. 평가 및 체크포인트 선택

### 7.1 기존 평가

기존 `Valid_Dataset`은 VoxCeleb trial pair를 읽는다. 각 utterance embedding의 cosine score를 계산하고 EER을 산출하여 체크포인트를 평가한다.

### 7.2 역할 분류 평가

> **[변경]** trial pair와 EER 계산을 제거하고 발화별 `argmax(logits)`를 계산한다.

```text
prediction = argmax(logits, dim=-1)
accuracy = correct_utterances / total_utterances
```

> **[변경]** 프로젝트 규칙에 따라 Train에서 별도 validation set을 만들지 않고 Test를 최종 평가에만 사용한다.

- epoch 선택은 사전에 고정한 schedule을 따른다.
- Test Accuracy를 이용한 early stopping이나 checkpoint 선택을 하지 않는다.
- Stage별 비교가 필요하면 Test를 반복 조회하지 않고, 최종 후보 하나를 확정한 후 한 번 평가한다.
- 체크포인트에는 학습 epoch, optimizer state, config, git commit, random seed를 기록한다.

---

## 8. 추론 및 결과 CSV

기존 `utils/get_embd_w2v.py`는 hard-coded checkpoint와 VoxCeleb trial 파일을 사용하여 embedding과 EER을 계산한다.

> **[변경]** 현재 프로젝트 전용 `inference.py`를 추가하고 경로를 CLI 인자로 받는다.

```bash
python inference.py \
  --config conf/role/inference.yaml \
  --checkpoint artifacts/checkpoints/role_best_or_last.pt \
  --manifest data/manifests/test.csv \
  --output artifacts/test_predictions.csv
```

출력 형식:

```text
audio_file,startAt,endAt,speaker
651e..._20220101.wav,348,1765,0
651e..._20220101.wav,2032,6562,1
```

> **[추가]** inference 시 다음 불변조건을 검사한다.

- 입력 manifest 행 수와 출력 CSV 행 수가 동일함
- 입력 행 순서가 보존됨
- 출력 label이 정수 `0` 또는 `1`뿐임
- `audio_file`, `startAt`, `endAt`이 입력과 동일함
- 전사 및 앞뒤 발화 정보가 코드 경로에 전달되지 않음

---

## 9. 구현 파일 계획

원본 저장소 코드는 `third_party/w2v-BERT-2.0_SV`에 고정 commit으로 보관하고, 현재 과제용 코드는 프로젝트 루트에서 관리한다. 원본을 직접 대규모 수정하지 않고 필요한 모듈을 import하거나 최소 patch를 적용한다.

> **[추가]** 예정 파일:

```text
third_party/w2v-BERT-2.0_SV/       # upstream 고정 commit

src/m2w2v/
├── data/
│   ├── manifest.py                # JSON → 허용 필드 manifest
│   ├── role_dataset.py            # 구간 읽기, 8k→16k
│   ├── collate.py                 # duration bucket, padding, mask
│   └── validation.py              # 데이터 불변조건 검사
├── models/
│   ├── sv_backbone.py             # 공개 SV checkpoint loader
│   ├── masked_pooling.py           # padding-aware pooling
│   └── role_classifier.py         # 256 → 2 classifier
├── training/
│   ├── train_frozen.py            # Stage 1
│   ├── train_adapter.py           # Stage 2
│   └── trainer.py                 # CE/Accuracy/checkpoint
└── inference.py

conf/role/
├── frozen.yaml
├── adapter.yaml
└── inference.yaml

tests/
├── test_manifest.py
├── test_audio_slicing.py
├── test_label_mapping.py
├── test_masked_pooling.py
└── test_inference_csv.py
```

원본 코드의 hard-coded `/work/zl389/...` 경로는 사용하지 않는다. 모든 데이터, checkpoint, output 경로는 YAML 또는 CLI에서 주입한다.

---

## 10. 실행 흐름

> **[추가]** 최종적으로 다음 명령 흐름을 제공한다.

```bash
# 1. 환경 및 upstream 준비
python scripts/setup_w2v_bert_sv.py

# 2. manifest 생성 및 검증
python -m m2w2v.data.manifest \
  --data-root data \
  --output-dir data/manifests

# 3. 공개 SV checkpoint로 frozen embedding 캐시
python -m m2w2v.training.train_frozen \
  --config conf/role/frozen.yaml

# 4. adapter/pooling 미세조정
python -m m2w2v.training.train_adapter \
  --config conf/role/adapter.yaml \
  --pretrain artifacts/checkpoints/frozen_last.pt

# 5. 최종 Test 추론 및 CSV 생성
python inference.py \
  --config conf/role/inference.yaml \
  --checkpoint artifacts/checkpoints/adapter_last.pt \
  --output artifacts/test_predictions.csv
```

---

## 11. 산출물

> **[변경]** 기존 EER/trial 중심 산출물을 역할 분류 산출물로 교체한다.

```text
artifacts/
├── checkpoints/
│   ├── frozen_last.pt
│   └── adapter_last.pt
├── embeddings/
│   ├── train_embeddings.npy
│   └── train_index.csv
├── logs/
│   ├── frozen_metrics.jsonl
│   └── adapter_metrics.jsonl
├── test_predictions.csv
├── metrics.json
└── resolved_config.yaml
```

`metrics.json`에는 최소한 다음 정보를 기록한다.

```json
{
  "test_accuracy": 0.0,
  "num_train_calls": 29200,
  "num_train_utterances": 889358,
  "num_test_calls": 3640,
  "num_test_utterances": 111947,
  "label_mapping": {
    "119_responder": 0,
    "caller": 1
  },
  "sample_rate": 16000,
  "base_checkpoint": "model_lmft_0.14.pth"
}
```

---

## 12. 검증 기준

구현 완료는 다음 조건을 모두 만족할 때로 정의한다.

### 데이터

- Train 29,200개, Test 3,640개 통화가 모두 manifest에 포함됨
- Train 889,358개, Test 111,947개 발화가 누락 없이 포함됨
- 모든 발화가 `startAt`, `endAt` 기준으로 정확히 잘림
- 모델 입력에 `text`와 금지된 annotation이 포함되지 않음

### 모델

- 공개 SV checkpoint에서 encoder/adapter/pooling 가중치가 정상 로딩됨
- 기존 ArcFace classifier 가중치가 로딩되지 않음
- output logits shape이 `[batch, 2]`임
- `0=119대원`, `1=신고자` mapping이 전체 코드에서 동일함
- padding을 늘려도 유효 구간 embedding이 허용 오차 내에서 유지됨

### 학습

- A100 40GB에서 Stage 1과 Stage 2가 OOM 없이 실행됨
- BF16에서 loss가 NaN/Inf가 되지 않음
- resume 시 optimizer/scheduler/epoch가 복구됨
- Test를 checkpoint 선택이나 early stopping에 사용하지 않음

### 추론

- `inference.py` 한 번으로 최종 CSV가 생성됨
- 출력 행 수가 111,947개임
- 출력 label이 모두 `0` 또는 `1`임
- CSV 컬럼 순서가 `audio_file,startAt,endAt,speaker`임

---

## 13. 최종 결정

기존 저장소에서 유지하는 핵심은 다음과 같다.

- W2V-BERT 2.0 encoder
- Layer Adapter 기반 multi-layer feature aggregation
- Attentive Statistics Pooling
- 256차원 speaker embedding
- BF16 기반 PyTorch 학습 구조

> **[변경]** 데이터 단위를 화자별 전체 wav에서 annotation 기반 발화 구간으로 바꾼다.
>
> **[변경]** 수천 명 화자용 ArcFace를 신고자/대원용 2-class classifier로 바꾼다.
>
> **[변경]** 짧은 발화 반복을 제거하고 duration bucket과 padding mask를 사용한다.
>
> **[변경]** EER/trial 평가를 발화 Accuracy와 결과 CSV 생성으로 바꾼다.
>
> **[변경]** 8-GPU 3-stage 재학습 대신 공개 SV checkpoint에서 시작하여 frozen head 학습 → adapter/pooling 미세조정 순서로 단일 A100에 맞춘다.
>
> **[제외]** 5~6초 LMFT와 structured pruning은 기본 학습 범위에서 제외한다.

