from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PretrainedConfig, PreTrainedModel, Wav2Vec2BertConfig, Wav2Vec2BertModel
from transformers.modeling_outputs import SequenceClassifierOutput


class W2VBertRoleConfig(PretrainedConfig):
    model_type = "w2v-bert-role-classification"

    def __init__(
        self,
        *,
        backbone_config: dict[str, Any] | None = None,
        base_model_name: str = "facebook/w2v-bert-2.0",
        adapter_dim: int = 128,
        embedding_dim: int = 256,
        classifier_hidden_dim: int = 128,
        classifier_dropout: float = 0.2,
        freeze_backbone: bool = True,
        freeze_sv_frontend: bool = False,
        decision_threshold: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(num_labels=2, **kwargs)
        self.backbone_config = backbone_config or {}
        self.base_model_name = base_model_name
        self.adapter_dim = adapter_dim
        self.embedding_dim = embedding_dim
        self.classifier_hidden_dim = classifier_hidden_dim
        self.classifier_dropout = classifier_dropout
        self.freeze_backbone = freeze_backbone
        self.freeze_sv_frontend = freeze_sv_frontend
        self.decision_threshold = decision_threshold


class MaskedAttentiveStatisticsPooling(nn.Module):
    """Original SV ASP with padding-aware attention normalization."""

    expansion = 2

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=1),
            nn.Softmax(dim=2),
        )

    def forward(self, features: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        scores = self.attention[:-1](features.transpose(1, 2))
        if attention_mask is not None:
            mask = attention_mask[:, None, :].to(dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=2).transpose(1, 2)
        mean = torch.sum(features * weights, dim=1)
        std = torch.sqrt(
            (torch.sum(features.square() * weights, dim=1) - mean.square()).clamp(1e-5)
        )
        return torch.cat([mean, std], dim=1)


class W2VBertForRoleClassification(PreTrainedModel):
    config_class = W2VBertRoleConfig
    base_model_prefix = "backbone"
    main_input_name = "input_features"
    supports_gradient_checkpointing = True

    def __init__(self, config: W2VBertRoleConfig) -> None:
        super().__init__(config)
        if not config.backbone_config:
            raise ValueError("backbone_config is required to construct W2V-BERT")

        backbone_config = Wav2Vec2BertConfig.from_dict(config.backbone_config)
        backbone_config.output_hidden_states = True
        backbone_config.apply_spec_augment = False
        self.backbone = Wav2Vec2BertModel(backbone_config)
        # The upstream SV implementation removes this unused parameter and bypasses
        # SpecAugment. Removing it here preserves exact checkpoint compatibility.
        if hasattr(self.backbone, "masked_spec_embed"):
            delattr(self.backbone, "masked_spec_embed")

        hidden_size = backbone_config.hidden_size
        hidden_state_count = backbone_config.num_hidden_layers + 1
        self.adapter_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, config.adapter_dim),
                    nn.LayerNorm(config.adapter_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(config.adapter_dim, config.adapter_dim),
                )
                for _ in range(hidden_state_count)
            ]
        )
        aggregated_dim = config.adapter_dim * hidden_state_count
        self.pooling = MaskedAttentiveStatisticsPooling(aggregated_dim, config.adapter_dim)
        self.bottleneck = nn.Linear(aggregated_dim * self.pooling.expansion, config.embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(config.embedding_dim, config.classifier_hidden_dim),
            nn.LayerNorm(config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.classifier_hidden_dim, 2),
        )
        self.post_init()
        self.apply_freezing()

    def apply_freezing(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = not self.config.freeze_backbone
        for module in (self.adapter_layers, self.pooling, self.bottleneck):
            for parameter in module.parameters():
                parameter.requires_grad = not self.config.freeze_sv_frontend
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True) -> W2VBertForRoleClassification:
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        if self.config.freeze_sv_frontend:
            self.adapter_layers.eval()
            self.pooling.eval()
            self.bottleneck.eval()
        return self

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None
    ) -> None:
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def gradient_checkpointing_disable(self) -> None:
        self.backbone.gradient_checkpointing_disable()

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **_: Any,
    ) -> SequenceClassifierOutput:
        outputs = self.backbone(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) != len(self.adapter_layers):
            raise RuntimeError(
                f"Expected {len(self.adapter_layers)} hidden states, got "
                f"{0 if hidden_states is None else len(hidden_states)}"
            )

        adapted = [
            adapter(hidden)
            for adapter, hidden in zip(self.adapter_layers, hidden_states, strict=True)
        ]
        aggregated = torch.cat(adapted, dim=-1)
        if attention_mask is not None and attention_mask.shape[1] != aggregated.shape[1]:
            raise RuntimeError(
                "Feature attention mask length does not match W2V-BERT hidden-state length: "
                f"{attention_mask.shape[1]} != {aggregated.shape[1]}"
            )
        embeddings = self.bottleneck(self.pooling(aggregated, attention_mask))
        logits = self.classifier(embeddings)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)

    @classmethod
    def from_initial_checkpoint(
        cls,
        *,
        base_model_name: str,
        initialization: str,
        sv_checkpoint_path: str | Path | None,
        sv_checkpoint_repo_id: str,
        sv_checkpoint_filename: str,
        adapter_dim: int,
        embedding_dim: int,
        classifier_hidden_dim: int,
        classifier_dropout: float,
        freeze_backbone: bool,
        freeze_sv_frontend: bool,
    ) -> W2VBertForRoleClassification:
        checkpoint_path: Path | None = None
        if initialization == "sv_lmft":
            if sv_checkpoint_path:
                checkpoint_path = Path(sv_checkpoint_path).expanduser().resolve()
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        f"SV checkpoint does not exist: {checkpoint_path}. "
                        "Remove the model.sv_checkpoint.path override to download "
                        "model_lmft_0.14.pth automatically from Hugging Face, or provide "
                        "the absolute path to an existing file."
                    )
            else:
                checkpoint_path = Path(
                    hf_hub_download(
                        repo_id=sv_checkpoint_repo_id,
                        filename=sv_checkpoint_filename,
                    )
                )
        elif initialization != "facebook":
            raise ValueError(f"Unknown model initialization: {initialization}")

        backbone_config = Wav2Vec2BertConfig.from_pretrained(base_model_name)
        backbone_config.output_hidden_states = True
        backbone_config.apply_spec_augment = False
        config = W2VBertRoleConfig(
            backbone_config=backbone_config.to_dict(),
            base_model_name=base_model_name,
            adapter_dim=adapter_dim,
            embedding_dim=embedding_dim,
            classifier_hidden_dim=classifier_hidden_dim,
            classifier_dropout=classifier_dropout,
            freeze_backbone=freeze_backbone,
            freeze_sv_frontend=freeze_sv_frontend,
        )
        model = cls(config)

        if initialization == "facebook":
            pretrained = Wav2Vec2BertModel.from_pretrained(base_model_name)
            pretrained_state = pretrained.state_dict()
            pretrained_state.pop("masked_spec_embed", None)
            model.backbone.load_state_dict(pretrained_state, strict=True)
            del pretrained
        else:
            assert checkpoint_path is not None
            model.load_sv_checkpoint(checkpoint_path)

        model.apply_freezing()
        return model

    def load_sv_checkpoint(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        try:
            original_state = checkpoint["modules"]["spk_model"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Expected an upstream checkpoint containing modules['spk_model']"
            ) from error

        mapped_state = map_upstream_sv_state_dict(original_state)
        incompatible = self.load_state_dict(mapped_state, strict=False)
        allowed_missing = {key for key in self.state_dict() if key.startswith("classifier.")}
        unexpected_missing = set(incompatible.missing_keys) - allowed_missing
        unexpected = set(incompatible.unexpected_keys)
        if unexpected_missing or unexpected:
            raise RuntimeError(
                "SV checkpoint is not architecture-compatible. "
                f"Missing={sorted(unexpected_missing)}, unexpected={sorted(unexpected)}"
            )


def map_upstream_sv_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map Audio2Vec_based_Adapter keys to this project's unified backbone wrapper."""
    mapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("front.encoder."):
            mapped[f"backbone.{key.removeprefix('front.encoder.')}"] = value
        elif key.startswith(("adapter_layers.", "pooling.", "bottleneck.")):
            mapped[key] = value
    return mapped
