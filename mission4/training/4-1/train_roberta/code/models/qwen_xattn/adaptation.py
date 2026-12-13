"""rx_align_accum_jacc's multimodal pretraining (masked reconstruction + optional contrastive) for the Qwen decoder.

Everything except the text objective is AudioTextAdaptation unchanged: single-utterance samples, text/audio/both
masking 40/40/20, 2-layer audio reconstruction decoder over the fused final hidden states against a frozen FP32
original AuT, InfoNCE between the pre-fusion text (decoder layer 18, before the first cross-attention block) and the
student AuT frames.

Text objective: the decoder cannot read a masked token's own position bidirectionally, so a masked token i is
predicted from the hidden state at i - 1 through the base model's own frozen LM head (next-token prediction on the
corrupted sequence). That position sees the left context and, through cross-attention, the whole utterance audio.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.qwen_xattn.model import QwenAudioXAttnClassifier, load_lm_head
from models.roberta_xattn.adaptation import AudioTextAdaptation


class QwenAudioTextAdaptation(AudioTextAdaptation):
    def _init_text_head(self, classifier: QwenAudioXAttnClassifier) -> None:
        # Not a registered submodule: frozen public weights, never saved in checkpoints.
        self._lm_head = [load_lm_head(classifier.model_name, classifier.revision)]

    def _text_loss(self, hidden: torch.Tensor, labels: torch.Tensor, modes: torch.Tensor):
        batch_size = hidden.shape[0]
        zero = hidden.float().sum() * 0.0
        masked = labels.ne(-100) & ((modes == 0) | (modes == 2))[:, None]
        masked[:, 0] = False  # nothing precedes the first token
        example_ids, token_positions = masked.nonzero(as_tuple=True)
        empty = torch.zeros((), device=hidden.device, dtype=torch.long)
        if example_ids.numel() == 0:
            return zero, empty, empty
        selected = hidden[example_ids, token_positions - 1]
        targets = labels[example_ids, token_positions]
        lm_head = self._lm_head[0]
        token_losses, correct = [], torch.zeros((), device=hidden.device, dtype=torch.long)
        for start in range(0, selected.shape[0], 256):
            logits = lm_head(selected[start:start + 256].to(lm_head.weight.dtype)).float()
            target = targets[start:start + 256]
            token_losses.append(F.cross_entropy(logits, target, reduction="none"))
            correct = correct + logits.argmax(dim=-1).eq(target).sum()
        losses = torch.cat(token_losses)
        sums = torch.zeros(batch_size, device=hidden.device, dtype=torch.float32).index_add(0, example_ids, losses)
        counts = torch.bincount(example_ids, minlength=batch_size)
        active = counts > 0
        return (sums[active] / counts[active].float()).mean(), correct, counts.sum()
