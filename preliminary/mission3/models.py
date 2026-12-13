"""Load each ensemble member and return per-call sigmoid probabilities [calls, 9]."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class CLSClassifier(nn.Module):
    """RoBERTa 인코더 → [CLS] 벡터 → Dropout → Linear(hidden, 9) 분류기. 팀원 학습 코드와 state_dict 키가 같다."""

    def __init__(self, encoder_dir: Path, n_class: int, dropout: float = 0.1) -> None:
        """encoder_dir의 config로 빈 인코더를 만든다. 가중치는 체크포인트의 state_dict로 채운다."""
        super().__init__()
        self.enc = AutoModel.from_config(AutoConfig.from_pretrained(encoder_dir))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, n_class)

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """토크나이저 출력을 받아 증상별 로짓 [batch, n_class]를 낸다."""
        return self.head(self.drop(self.enc(**inputs).last_hidden_state[:, 0]))


@torch.no_grad()
def _run(model, tokenizer, texts: list[str], max_length: int, batch: int, device, autocast: bool, llm: bool = False):
    """텍스트를 batch 단위로 토크나이즈(max_length에서 자름)해 모델에 넣고 sigmoid 확률 [len(texts), 9]를 모은다.

    autocast면 bf16으로 계산한다. llm=True면 Hugging Face 분류 모델 출력(.logits)에서 로짓을 꺼낸다.
    """
    output = []
    for start in range(0, len(texts), batch):
        encoded = tokenizer(texts[start:start + batch], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
            logits = model(**encoded)
        logits = (logits.logits if llm else logits).float()
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def predict_team_sam(spec: dict, root: Path, texts: list[str], symptoms: list[str], device, batch: int) -> np.ndarray:
    """팀원 SAM 체크포인트(FP16 state_dict)를 FP32로 올려 CLSClassifier에 싣고 확률 [calls, 9]를 계산한다.

    체크포인트의 증상 순서가 설정과 다르면 오류를 낸다. config·tokenizer는 spec["backbone"](TAPT 인코더) 폴더에서 읽는다.
    """
    checkpoint = torch.load(root / spec["checkpoint"], map_location="cpu", weights_only=False)
    if list(checkpoint["symptoms"]) != symptoms:
        raise ValueError(f"{spec['checkpoint']}: symptom order differs")
    backbone = root / spec["backbone"]
    model = CLSClassifier(backbone, len(symptoms))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["state"].items()})
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    return _run(model, tokenizer, texts, int(spec["max_length"]), batch, device, autocast=device.type == "cuda")


def predict_qwen_qlora(spec: dict, root: Path, texts: list[str], symptoms: list[str], device, batch: int) -> np.ndarray:
    """Qwen 기반 모델을 NF4 4-bit로 읽고 LoRA adapter를 붙여 확률 [calls, 9]를 계산한다. 학습·평가 때와 같은 방식으로 불러온다.

    CUDA가 필요하다. 분류 헤드(score)는 adapter 파일에 저장된 값을 FP32 헤드에 그대로 복사해 반올림 오차를 막는다.
    """
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

    if device.type != "cuda":
        raise RuntimeError("the 4-bit Qwen member requires CUDA")
    base, adapter = root / spec["base"], root / spec["adapter"]
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(symptoms), dtype=torch.bfloat16, device_map={"": device.index or 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    # Training promoted the head to FP32 before attaching LoRA; repeat it so the saved head is not rounded.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as file:
        saved = file.get_tensor("base_model.model.score.weight")
    active = model.base_model.model.score.modules_to_save["default"].weight
    with torch.no_grad():
        active.copy_(saved.to(device=active.device, dtype=active.dtype))
    model.eval()
    return _run(model, tokenizer, texts, int(spec["max_length"]), batch, device, autocast=False, llm=True)


PREDICTORS = {"team_sam": predict_team_sam, "qwen_qlora": predict_qwen_qlora}
