"""Shared Qwen sequence-classifier construction for the M3 LLM experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from models.m3_data import SYMPTOMS

MODEL_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json")


def _cached_or_remote(name: str, *, required_any: tuple[str, ...]) -> str:
    """요청한 파일을 포함한 캐시 스냅샷만 반환하고 아니면 원래 Hub ID를 사용한다.

    로컬 전용 스냅샷 다운로드는 일부 파일만 있는 스냅샷을 반환할 수 있다.
    이를 Transformers에 넘기면 빠진 파일을 내려받지 않으므로 필요한 파일이 없으면 원격 ID로 되돌린다.
    스냅샷 다운로드에 실패해도 원래 Hub 저장소 ID를 반환한다.
    """
    if Path(name).exists():
        return name
    try:
        snapshot = Path(snapshot_download(name, local_files_only=True))
    except Exception:
        return name
    if any((snapshot / filename).is_file() for filename in required_any):
        return str(snapshot)
    return name


def load_tokenizer(name: str):
    """모델 이름에서 토크나이저를 불러와 패딩 설정을 맞춘다.

    패딩 토큰이 없으면 EOS 토큰을 쓰고 패딩 방향을 오른쪽으로 설정한다.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        _cached_or_remote(name, required_any=TOKENIZER_FILES)
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_full_classifier(
    name: str,
    tokenizer,
    *,
    checkpoint_dir: str | Path | None = None,
    gradient_checkpointing: bool = False,
):
    """모든 파라미터를 학습하는 BF16 Qwen 분류기를 불러온다.

    학습 중 8비트로 양자화되는 것은 모델 가중치가 아니라 옵티마이저 상태다.
    정수 양자화 모델 가중치는 그래디언트를 받을 수 없어 ``load_in_8bit=True``는 전체 파라미터 미세조정이 아니다.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("full Qwen fine-tuning requires CUDA")
    source = (
        str(checkpoint_dir)
        if checkpoint_dir is not None
        else _cached_or_remote(name, required_any=MODEL_WEIGHT_FILES)
    )
    kwargs = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    if checkpoint_dir is None:
        kwargs["num_labels"] = len(SYMPTOMS)
    model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs).to("cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model.enable_input_require_grads()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def collate_calls(tokenizer, max_length: int):
    """토크나이저와 최대 길이를 적용하는 배치 결합 함수를 반환한다."""
    def collate(batch: list[tuple[str, np.ndarray]]) -> dict[str, torch.Tensor]:
        """텍스트 배치를 패딩·절단하고 [배치, 9] float32 라벨을 텐서에 추가한다."""
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts), truncation=True, max_length=max_length,
            padding=True, return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(np.stack(labels), dtype=torch.float32)
        return encoded
    return collate


def load_classifier(
    name: str,
    tokenizer,
    *,
    adapter_dir: str | Path | None = None,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = True,
):
    """4비트 기반 모델에 QLoRA를 적용하거나 지정된 학습 어댑터를 불러온다.

    새 어댑터는 분류기 ``score`` 헤드를 저장 대상에 포함한다.
    기존 어댑터를 읽을 때는 저장된 FP32 ``score`` 가중치를 다시 복원한다.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit QLoRA experiment requires CUDA")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        _cached_or_remote(name, required_any=MODEL_WEIGHT_FILES),
        num_labels=len(SYMPTOMS),
        quantization_config=quantization,
        device_map={"": torch.cuda.current_device()},
        dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    # The training preparation promotes the classifier head to FP32. Apply it
    # before both fresh LoRA creation and adapter reload; otherwise reload
    # silently rounds the trained FP32 head to BF16 and changes predictions.
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=gradient_checkpointing and adapter_dir is None,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if adapter_dir is not None:
        adapter_dir = Path(adapter_dir)
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        # Explicitly restore the trained head from PEFT's flattened save key.
        with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as file:
            saved_score = file.get_tensor("base_model.model.score.weight")
        active_score = peft_model.base_model.model.score.modules_to_save["default"].weight
        with torch.no_grad():
            active_score.copy_(saved_score.to(device=active_score.device, dtype=active_score.dtype))
        return peft_model
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save=["score"],
    )
    return get_peft_model(model, lora)
