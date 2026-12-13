"""Masked multimodal reconstruction and optional audio/text contrastive adaptation."""
from __future__ import annotations
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.qwen3_omni_cls.model import run_audio_tower_layers
from models.roberta_xattn.model import RobertaAudioXAttnClassifier


def multi_positive_infonce(text_embedding: torch.Tensor, audio_embedding: torch.Tensor, pair_ids: torch.Tensor,
                           temperature: float) -> Dict[str, torch.Tensor]:
    """Symmetric InfoNCE over L2-normalized pairs; all samples sharing a transcript identity are positives.
    Anchors whose batch has no negative are excluded."""
    zero = (text_embedding.sum() + audio_embedding.sum()) * 0.0
    empty_count = torch.zeros((), device=text_embedding.device, dtype=torch.long)
    if pair_ids.numel() < 2:
        return {
            "loss": zero,
            "retrieval_correct": empty_count,
            "retrieval_count": empty_count,
            "anchor_count": empty_count,
            "group_count": torch.unique(pair_ids).numel() if pair_ids.numel() else empty_count,
            "duplicate_group_count": empty_count,
        }

    positives = pair_ids[:, None].eq(pair_ids[None, :])
    eligible = positives.sum(dim=1) < pair_ids.numel()
    eligible_count = eligible.sum()
    unique_ids, group_sizes = torch.unique(pair_ids, return_counts=True)
    duplicate_groups = group_sizes.gt(1).sum()
    if not bool(eligible_count):
        return {
            "loss": zero,
            "retrieval_correct": empty_count,
            "retrieval_count": empty_count,
            "anchor_count": empty_count,
            "group_count": unique_ids.numel(),
            "duplicate_group_count": duplicate_groups,
        }

    logits = text_embedding @ audio_embedding.T / temperature
    negative_infinity = torch.finfo(logits.dtype).min

    def directional_loss(scores):
        log_denominator = torch.logsumexp(scores, dim=1)
        log_positive = torch.logsumexp(scores.masked_fill(~positives, negative_infinity), dim=1)
        predicted = scores.argmax(dim=1)
        correct = positives[torch.arange(scores.shape[0], device=scores.device), predicted]
        return (log_denominator - log_positive)[eligible].mean(), correct[eligible].sum()

    text_to_audio, correct_ta = directional_loss(logits)
    audio_to_text, correct_at = directional_loss(logits.T)
    anchors = eligible_count * 2
    return {
        "loss": (text_to_audio + audio_to_text) * 0.5,
        "retrieval_correct": correct_ta + correct_at,
        "retrieval_count": anchors,
        "anchor_count": anchors,
        "group_count": unique_ids.numel(),
        "duplicate_group_count": duplicate_groups,
    }


class AudioTextAdaptation(nn.Module):
    """Masked reconstruction with a frozen clean AuT teacher and optional contrastive alignment."""

    CONTRASTIVE_DIM = 256
    TEXT_PROJECTION_KEYS = ("contrast_text_projection.",)
    AUDIO_PROJECTION_KEYS = ("contrast_audio_projection.",)

    def __init__(self, classifier: RobertaAudioXAttnClassifier, lambda_audio: float = 1.0,
                 contrastive_weight: float = 0.0, contrastive_temperature: float = 0.07):
        super().__init__()
        if not classifier.aut_shared_final:
            raise ValueError("AudioTextAdaptation requires a classifier with aut_shared_final=True")
        if not math.isfinite(float(contrastive_weight)) or contrastive_weight < 0:
            raise ValueError("contrastive_weight must be finite and nonnegative")
        if not math.isfinite(float(contrastive_temperature)) or contrastive_temperature <= 0:
            raise ValueError("contrastive_temperature must be finite and positive")

        # Classification is not an adaptation objective; fine-tuning uses a fresh trainable head.
        classifier.head.requires_grad_(False)
        self.classifier = classifier
        self.lambda_audio = float(lambda_audio)
        self.contrastive_weight = float(contrastive_weight)
        self.contrastive_temperature = float(contrastive_temperature)

        hidden_size = classifier.hidden_size
        self._init_text_head(classifier)

        audio_dim = classifier.aut.config.output_dim
        decoder_dim = 512
        self.audio_query = nn.Linear(audio_dim, decoder_dim)
        self.audio_memory = nn.Linear(hidden_size, decoder_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.audio_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.audio_output = nn.Linear(decoder_dim, audio_dim)
        if self.contrastive_weight > 0:
            self.contrast_text_projection = nn.Sequential(
                nn.Linear(hidden_size, self.CONTRASTIVE_DIM),
                nn.GELU(),
                nn.Linear(self.CONTRASTIVE_DIM, self.CONTRASTIVE_DIM),
            )
            self.contrast_audio_projection = nn.Sequential(
                nn.Linear(audio_dim, self.CONTRASTIVE_DIM),
                nn.GELU(),
                nn.Linear(self.CONTRASTIVE_DIM, self.CONTRASTIVE_DIM),
            )

        # Keep a full-precision copy: targets are always generated from the original, clean AuT.
        from dataset_frame.audio_cache import load_audio_tower

        self.teacher = load_audio_tower("cpu", torch.float32).requires_grad_(False).eval()

    def _init_text_head(self, classifier) -> None:
        """Masked-token prediction head over the classifier's fused text hidden states."""
        embeddings = classifier.enc.get_input_embeddings()
        hidden_size = classifier.hidden_size
        vocab_size = embeddings.weight.shape[0]
        # AutoModel exposes no LM transform here; initialize dense/LN/bias anew and tie only the token decoder.
        self.mlm_dense = nn.Linear(hidden_size, hidden_size)
        self.mlm_layer_norm = nn.LayerNorm(hidden_size)
        self.mlm_decoder = nn.Linear(hidden_size, vocab_size, bias=False)
        self.mlm_decoder.weight = embeddings.weight
        self.mlm_bias = nn.Parameter(torch.zeros(vocab_size))

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @staticmethod
    def _sinusoidal_positions(position_ids: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
        positions = position_ids.to(dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        table = torch.zeros(position_ids.numel(), dim, device=positions.device, dtype=torch.float32)
        table[:, 0::2] = torch.sin(positions * frequencies)
        table[:, 1::2] = torch.cos(positions * frequencies[: table[:, 1::2].shape[1]])
        return table.to(dtype=dtype)

    def _text_loss(self, hidden: torch.Tensor, labels: torch.Tensor, modes: torch.Tensor):
        batch_size = hidden.shape[0]
        zero = hidden.float().sum() * 0.0
        masked = labels.ne(-100) & ((modes == 0) | (modes == 2))[:, None]
        example_ids, token_positions = masked.nonzero(as_tuple=True)
        if example_ids.numel() == 0:
            return zero, torch.zeros((), device=hidden.device, dtype=torch.long), torch.zeros(
                (), device=hidden.device, dtype=torch.long
            )

        selected = hidden[example_ids, token_positions]
        targets = labels[example_ids, token_positions]
        token_losses = []
        correct = torch.zeros((), device=hidden.device, dtype=torch.long)
        # Bound the vocabulary-logit working set for long utterances / larger batches.
        for start in range(0, selected.shape[0], 256):
            end = min(start + 256, selected.shape[0])
            transformed = self.mlm_dense(selected[start:end].to(self.mlm_dense.weight.dtype))
            transformed = self.mlm_layer_norm(F.gelu(transformed))
            logits = self.mlm_decoder(transformed) + self.mlm_bias
            target = targets[start:end]
            token_losses.append(F.cross_entropy(logits.float(), target, reduction="none"))
            correct = correct + logits.argmax(dim=-1).eq(target).sum()

        losses = torch.cat(token_losses)
        sums = torch.zeros(batch_size, device=hidden.device, dtype=torch.float32).index_add(0, example_ids, losses)
        counts = torch.bincount(example_ids, minlength=batch_size)
        active = counts > 0
        text_loss = (sums[active] / counts[active].float()).mean()
        return text_loss, correct, counts.sum()

    def _teacher_targets(self, clean_feats: torch.Tensor, feat_lens: torch.Tensor) -> torch.Tensor:
        device_type = clean_feats.device.type
        old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
                x = clean_feats.T.to(dtype=self.teacher.conv_out.weight.dtype)
                return run_audio_tower_layers(self.teacher, x, feat_lens, ("out",))[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32

    def _audio_loss(
        self,
        hidden: torch.Tensor,
        student_frames: torch.Tensor,
        batch: Dict,
        modes: torch.Tensor,
    ):
        frame_sample = batch["frame_sample"].to(device=student_frames.device, dtype=torch.long)
        audio_mask = batch["audio_mask"].to(device=student_frames.device, dtype=torch.bool)
        batch_size = hidden.shape[0]
        if frame_sample.numel() != student_frames.shape[0] or audio_mask.numel() != student_frames.shape[0]:
            raise ValueError("audio_mask and frame_sample must align with packed student AuT frames")
        active_modes = (modes == 1) | (modes == 2)
        if frame_sample.numel():
            audio_mask = audio_mask & active_modes[frame_sample]
        else:
            audio_mask = audio_mask & active_modes.new_empty((0,))

        zero = hidden.float().sum() * 0.0 + student_frames.float().sum() * 0.0
        target_count = audio_mask.sum()
        if not bool(target_count):
            return zero, target_count

        teacher_frames = self._teacher_targets(batch["clean_feats"], batch["x"]["feat_lens"])
        if teacher_frames.shape != student_frames.shape:
            raise ValueError(
                f"clean teacher/student AuT output shapes differ: {teacher_frames.shape} vs {student_frames.shape}"
            )

        memories = self.audio_memory(hidden.to(self.audio_memory.weight.dtype))
        per_example_losses = []
        for sample in range(batch_size):
            frame_indices = (frame_sample == sample).nonzero(as_tuple=True)[0]
            if frame_indices.numel() == 0:
                continue
            target_positions = audio_mask[frame_indices].nonzero(as_tuple=True)[0]
            if target_positions.numel() == 0:
                continue

            selected_frames = frame_indices[target_positions]
            query = self.audio_query(student_frames[selected_frames].to(self.audio_query.weight.dtype))
            query = query + self._sinusoidal_positions(target_positions, query.shape[-1], query.dtype)
            text_valid = batch["x"]["attention_mask"][sample].bool()
            memory = memories[sample : sample + 1, text_valid]
            decoded = self.audio_decoder(query.unsqueeze(0), memory)
            predictions = self.audio_output(decoded.squeeze(0)).float()
            targets = teacher_frames[selected_frames].float()
            cosine = F.cosine_similarity(predictions, targets, dim=-1)
            per_example_losses.append((1.0 - cosine).mean())

        if not per_example_losses:
            return zero, target_count
        return torch.stack(per_example_losses).mean(), target_count

    def _contrastive_loss(
        self, unimodal_text: torch.Tensor, student_frames: torch.Tensor, batch: Dict
    ) -> Dict[str, torch.Tensor]:
        x = batch["x"]
        if "text_visible" not in x or "audio_valid" not in batch or "pair_ids" not in batch:
            raise KeyError("contrastive adaptation requires text_visible, audio_valid, and pair_ids from collate_adaptation")
        visible = x["text_visible"].to(device=unimodal_text.device, dtype=torch.bool)
        if visible.shape != unimodal_text.shape[:2]:
            raise ValueError("text_visible must align with the classifier's text hidden states")
        text_counts = visible.sum(dim=1)
        text_pool = (unimodal_text.float() * visible.unsqueeze(-1)).sum(dim=1)
        text_pool = text_pool / text_counts.clamp_min(1).unsqueeze(-1)

        frame_sample = batch["frame_sample"].to(device=student_frames.device, dtype=torch.long)
        audio_valid = batch["audio_valid"].to(device=student_frames.device, dtype=torch.bool)
        if frame_sample.numel() != student_frames.shape[0] or audio_valid.numel() != student_frames.shape[0]:
            raise ValueError("audio_valid and frame_sample must align with packed student AuT frames")
        batch_size = unimodal_text.shape[0]
        audio_counts = torch.bincount(frame_sample[audio_valid], minlength=batch_size)
        audio_pool = student_frames.new_zeros((batch_size, student_frames.shape[-1])).index_add(
            0, frame_sample[audio_valid], student_frames[audio_valid]
        )
        audio_pool = audio_pool.float() / audio_counts.clamp_min(1).unsqueeze(-1)
        pair_ids = batch["pair_ids"].to(device=unimodal_text.device, dtype=torch.long)
        if pair_ids.shape != (batch_size,):
            raise ValueError("pair_ids must contain one stable transcript identity per example")

        text_embedding = F.normalize(
            self.contrast_text_projection(text_pool.to(self.contrast_text_projection[0].weight.dtype)).float(),
            dim=-1,
        )
        audio_embedding = F.normalize(
            self.contrast_audio_projection(audio_pool.to(self.contrast_audio_projection[0].weight.dtype)).float(),
            dim=-1,
        )
        valid = text_counts.gt(0) & audio_counts.gt(0)
        return multi_positive_infonce(text_embedding[valid], audio_embedding[valid], pair_ids[valid],
                                      self.contrastive_temperature)

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        x = batch["x"]
        model_x = {key: value for key, value in x.items() if key != "text_visible"}
        # One student AuT and one RoBERTa pass feed reconstruction and optional contrastive learning.
        student_encoded = self.classifier.encode_audio(model_x["feats"], model_x["feat_lens"])
        if self.contrastive_weight > 0:
            hidden, unimodal_text = self.classifier(**model_x, enc_feats=student_encoded, return_unimodal=True)
        else:
            hidden = self.classifier(**model_x, enc_feats=student_encoded, return_hidden=True)
            unimodal_text = None
        modes = batch["modes"].to(device=hidden.device, dtype=torch.long)
        text_loss, text_correct, text_count = self._text_loss(hidden, batch["text_labels"].to(hidden.device), modes)
        audio_loss, audio_count = self._audio_loss(hidden, student_encoded[0], batch, modes)
        if self.contrastive_weight > 0:
            contrast = self._contrastive_loss(unimodal_text, student_encoded[0], batch)
        else:
            zero = hidden.new_zeros((), dtype=torch.float32)
            empty = torch.zeros((), device=hidden.device, dtype=torch.long)
            contrast = {
                "loss": zero,
                "retrieval_correct": empty,
                "retrieval_count": empty,
                "anchor_count": empty,
                "group_count": empty,
                "duplicate_group_count": empty,
            }
        contrastive_loss = contrast["loss"]
        loss = text_loss + self.lambda_audio * audio_loss + self.contrastive_weight * contrastive_loss
        return {
            "loss": loss,
            "text_loss": text_loss,
            "audio_loss": audio_loss,
            "contrastive_loss": contrastive_loss,
            "contrastive_weighted_loss": self.contrastive_weight * contrastive_loss,
            "contrastive_retrieval_correct": contrast["retrieval_correct"],
            "contrastive_retrieval_count": contrast["retrieval_count"],
            "contrastive_anchor_count": contrast["anchor_count"],
            "contrastive_group_count": contrast["group_count"],
            "contrastive_duplicate_group_count": contrast["duplicate_group_count"],
            "text_correct": text_correct,
            "text_count": text_count,
            "audio_count": audio_count,
        }

    def checkpoint_state(self) -> dict:
        """Return adaptation state without the teacher, frozen AuT bases, or unused classifier head."""
        frozen_classifier = {f"classifier.{key}" for key in self.classifier._frozen_encoder_keys()}
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("teacher.")
            and not key.startswith("classifier.head.")
            and key not in frozen_classifier
        }

    def load_checkpoint_state(self, state: dict, *, allow_missing_contrastive: bool = False) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        frozen_classifier = {f"classifier.{key}" for key in self.classifier._frozen_encoder_keys()}
        missing = {
            key
            for key in missing
            if not key.startswith("teacher.") and not key.startswith("classifier.head.") and key not in frozen_classifier
        }
        if allow_missing_contrastive:
            allowed_prefixes = self.TEXT_PROJECTION_KEYS + self.AUDIO_PROJECTION_KEYS
            missing = {key for key in missing if not key.startswith(allowed_prefixes)}
        if missing or unexpected:
            raise KeyError(f"checkpoint mismatch: missing {sorted(missing)[:3]}, unexpected {unexpected[:3]}")
