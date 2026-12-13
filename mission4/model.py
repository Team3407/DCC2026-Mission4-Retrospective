"""Submission runtime: Qwen3.8-27B (transcript only) + PE-extended RoBERTa (transcript + utterance audio).

Only the arriving utterance text and 16 kHz audio are used; no label paths, file names, full-call length or disk
feature cache. Every step recomputes both members on the observed prefix; only this call's audio frames are cached,
and reset() clears all call state.

The two members are mixed per symptom with the weights stored in checkpoints/ensemble.pt.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Set before the first CUDA allocation; avoids NF4 model-loading fragmentation on 24 GiB cards.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor

from models.aut import load_aut
from models.qwen35_cls.stream import Qwen35TextStreamClassifier
from models.roberta_xattn.model import AUT_LORA_TARGETS, RobertaAudioXAttnClassifier, add_lora

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]
QWEN_MAX_TOKENS = 1024   # transcript tokens kept by the Qwen member (training maxlen)
ROBERTA_MAX_TOKENS = 1023  # content tokens after CLS (1024 usable positions)


class StreamingEnsemble:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        path = Path(ckpt_path).resolve()
        self.root = path.parent.parent
        cfg = torch.load(path, map_location="cpu", weights_only=True)
        if cfg["symptoms"] != SYMPTOMS:
            raise ValueError("Checkpoint symptom order does not match the organizer template")
        if not torch.cuda.is_available():
            raise RuntimeError("This NF4 submission requires an NVIDIA CUDA GPU; CPU inference is unsupported")
        if device == "cpu":
            print("[model] NF4 requires CUDA; using cuda:0", file=sys.stderr)
            device = "cuda:0"
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.weights = np.asarray(cfg["qwen_weights"], dtype=np.float32)
        if self.weights.shape != (9,) or not np.all((0 <= self.weights) & (self.weights <= 1)):
            raise ValueError("Expected nine convex ensemble weights")

        qwen_base, aut_dir, rb_assets = (self.root / cfg[k] for k in ("qwen_base", "aut_assets", "roberta_assets"))
        self.q_tok = AutoTokenizer.from_pretrained(qwen_base, local_files_only=True)
        self.rb_tok = AutoTokenizer.from_pretrained(rb_assets, local_files_only=True)
        self.fe = WhisperFeatureExtractor.from_pretrained(aut_dir, local_files_only=True)

        self.qwen = Qwen35TextStreamClassifier(str(qwen_base), 9, lora_r=16, device=str(self.device))
        qs = torch.load(self.root / cfg["qwen_checkpoint"], map_location="cpu", weights_only=True)
        self.qwen.load_checkpoint_state(qs)
        del qs
        self.qwen.eval()

        self.roberta = RobertaAudioXAttnClassifier(
            str(rb_assets), n_classes=9, use_audio=True, scope="full", head_type="accum", block_causal=True,
            accum_dim=512)
        aut = load_aut(aut_dir, torch.bfloat16)
        add_lora(aut, 16, AUT_LORA_TARGETS)
        self.roberta.aut = aut
        self.roberta.aut_shared_final = True
        self.roberta.audio_trainable = False
        rb = torch.load(self.root / cfg["roberta_checkpoint"], map_location="cpu", weights_only=True)
        self.roberta.load_checkpoint_state({k: v.float() if v.is_floating_point() else v for k, v in rb.items()})
        del rb
        self.roberta.to(self.device).eval().requires_grad_(False)
        self.reset()

    def reset(self):
        """No state is shared between calls; IDs and total lengths are never consumed."""
        self.texts = []
        self.q_ids = []
        self.q_probability = None
        self.rb_frames, self.rb_audio_utt, self.rb_audio_pos = [], [], []
        self.last_probabilities = np.zeros(9, dtype=np.float32)
        self.last_member_probabilities = None
        self.steps = 0

    def _mel(self, audio):
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < 400:  # shorter than one STFT window: no AuT frames (training rule)
            return None
        out = self.fe(audio, sampling_rate=16000, padding="longest", truncation=False,
                      return_attention_mask=True, return_tensors="np")
        n = int(out["attention_mask"][0].sum())
        return torch.as_tensor(out["input_features"][0, :, :n], device=self.device)

    def _rb_tokens(self):
        """CLS + capped transcript tokens; token -> 1-based utterance (CLS 0)."""
        joined, starts = "", []
        for text in self.texts:
            if joined:
                joined += " "
            starts.append(len(joined))
            joined += text
        enc = self.rb_tok(joined, truncation=True, max_length=ROBERTA_MAX_TOKENS, return_offsets_mapping=True,
                          add_special_tokens=False)
        ids = [self.rb_tok.cls_token_id, *enc["input_ids"]]
        mapping = [0, *[0 if b <= a else int(np.searchsorted(starts, a, side="right"))
                         for a, b in enc["offset_mapping"]]]
        return ids, mapping

    def _qwen(self):
        """Append the newest utterance (" " + text, EOS if empty) within the 1024-token cap and read its end."""
        remaining = QWEN_MAX_TOKENS - len(self.q_ids)
        if remaining > 0:
            new = (self.q_tok(" " + self.texts[-1], add_special_tokens=False)["input_ids"]
                   or [self.q_tok.eos_token_id])[:remaining]
            self.q_ids.extend(new)
            logits = self.qwen.last_logits(torch.tensor([self.q_ids]))
            self.q_probability = logits.sigmoid().cpu().numpy().astype(np.float16).astype(np.float32)
        # beyond the cap the readout stays at the last kept token, so the probability is unchanged
        return self.q_probability

    def _roberta(self, audio):
        ids, mapping = self._rb_tokens()
        if self.steps in mapping:  # later audio cannot reach any kept text token
            mel = self._mel(audio)
            if mel is not None:
                lens = torch.tensor([mel.shape[1]], device=self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    frames = self.roberta.encode_audio(mel.T, lens)[0]
                self.rb_frames.append(frames)
                self.rb_audio_utt.extend([self.steps] * len(frames))
                self.rb_audio_pos.extend(min(i, 511) for i in range(len(frames)))
        frames = (torch.cat(self.rb_frames, 0) if self.rb_frames
                  else torch.zeros((0, 2048), device=self.device, dtype=torch.bfloat16))
        F = max(1, len(frames))  # one masked padding frame keeps the attention softmax defined
        au = torch.zeros((1, F), dtype=torch.long, device=self.device)
        pos = torch.zeros_like(au)
        idx = torch.full_like(au, -1)
        if len(frames):
            au[0, :len(frames)] = torch.tensor(self.rb_audio_utt, device=self.device)
            pos[0, :len(frames)] = torch.tensor(self.rb_audio_pos, device=self.device)
            idx[0, :len(frames)] = torch.arange(len(frames), device=self.device)
        tok = torch.tensor([ids], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.roberta(input_ids=tok, attention_mask=torch.ones_like(tok),
                                  text_utt=torch.tensor([mapping], device=self.device), audio_utt=au, audio_pos=pos,
                                  audio_idx=idx, enc_feats=[frames],
                                  prefix_ends=torch.tensor([[len(ids) - 1]], device=self.device))
        return logits[0, 0].float().sigmoid().cpu().numpy().astype(np.float16).astype(np.float32)

    @torch.inference_mode()
    def predict(self, text: str, audio: np.ndarray):
        self.steps += 1
        self.texts.append(str(text or ""))
        q = self._qwen()
        r = self._roberta(audio)
        self.last_member_probabilities = {"qwen38_text": q.copy(), "roberta_public": r}
        # members rounded to FP16 as their stored probabilities were; mixed in FP32; one threshold .5 for all
        self.last_probabilities = self.weights * q + (1 - self.weights) * r
        return [s for s, p in zip(SYMPTOMS, self.last_probabilities) if p >= 0.5]
