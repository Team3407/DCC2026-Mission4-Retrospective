"""Utterance-level masked multimodal pretraining samples for the RoBERTa/AuT model.

Each sample contains exactly one selected utterance, chosen from the supplied prefix. Its waveform is converted to
100 Hz Whisper log-mels before AuT. Text masks cover whole whitespace-delimited words; audio masks cover 200–600 ms
log-mel spans. Other utterances are never added as text or audio. Intersections with another utterance's time span
are zeroed in both audio views and excluded from targets.

``estimate_mask_mean`` computes a fixed per-mel-channel fill value from a bounded, deterministic sample of fit
calls. Call it with fit data only and pass its result as ``mask_mean``; omitting it uses a fixed zero vector.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import unicodedata
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_frame.audio_cache import feature_extractor, utterance_logmels
from dataset_frame.dcc_dataset import TARGET_SR, load_waveform
from dataset_frame.prefix_dataset import aut_frames

MAX_LEN = 512
MEL_BINS = 128
MEL_HZ = 100
MIN_MASK_FRAMES = 20  # 200 ms at 100 Hz
MAX_MASK_FRAMES = 60  # 600 ms at 100 Hz
MIN_VALID_FRAMES = 60  # enough non-overlap audio for a 200 ms target and context


def _span_values(call, index: int) -> Optional[Tuple[int, int]]:
    if call.spans is None or index >= len(call.spans):
        return None
    start, end = call.spans[index]
    start, end = int(start), int(end)
    return (start, end) if end > start else None


def _word_spans(text: str) -> List[Tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _mel_overlap_mask(spans: Sequence[Tuple[int, int]], selected: int, mel_len: int) -> np.ndarray:
    """Frames intersecting dropped speech or its STFT boundary context, in selected-local mel coordinates."""
    masked = np.zeros(mel_len, dtype=bool)
    if selected < 0 or selected >= len(spans):
        return masked
    selected_start, selected_end = int(spans[selected][0]), int(spans[selected][1])
    for index, raw in enumerate(spans):
        if index == selected:
            continue
        start, end = int(raw[0]), int(raw[1])
        left, right = max(selected_start, start), min(selected_end, end)
        if right <= left:
            continue
        # Zeroing waveform intersections still lets a 25 ms STFT window see adjacent speech. Conservatively
        # hard-mask mel frames within 25 ms of either edge as well, in both teacher and student views.
        first = max(0, int(math.floor((left - selected_start - 25) / 10.0)))
        last = min(mel_len, int(math.ceil((right - selected_start + 25) / 10.0)))
        if last > first:
            masked[first:last] = True
    return masked


def _zero_waveform_overlaps(wav: np.ndarray, spans: Sequence[Tuple[int, int]], selected: int) -> np.ndarray:
    """Zero raw dropped-utterance intersections before feature extraction to prevent STFT speech leakage."""
    clean = wav.copy()
    if selected < 0 or selected >= len(spans):
        return clean
    selected_start, selected_end = int(spans[selected][0]), int(spans[selected][1])
    for index, raw in enumerate(spans):
        if index == selected:
            continue
        left = max(selected_start, int(raw[0]))
        right = min(selected_end, int(raw[1]))
        if right <= left:
            continue
        first = max(0, int(round(left * TARGET_SR / 1000.0)))
        last = min(len(clean), int(round(right * TARGET_SR / 1000.0)))
        if last > first:
            clean[first:last] = 0.0
    return clean


def _clean_runs(valid: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _eligible_utterances(call) -> List[int]:
    """Metadata-only candidates with text context and enough clean audio for a full-receptive-field target."""
    if call.spans is None or len(call.spans) != len(call.texts):
        return []
    eligible = []
    for index, text in enumerate(call.texts):
        if len(_word_spans(str(text))) < 2:
            continue
        span = _span_values(call, index)
        if span is None:
            continue
        duration = span[1] - span[0]
        # Whisper drops the final centered STFT frame: non-integral hops round down, not up.
        estimated_len = max(0, duration * TARGET_SR // 1000 // 160)
        overlap = _mel_overlap_mask(call.spans, index, estimated_len)
        valid = ~overlap
        runs = _clean_runs(valid)
        centers, supports = _aut_output_timeline(estimated_len)
        support_valid = np.asarray([valid[start:end + 1].all() for start, end in supports], dtype=bool)
        has_maskable_output = any(
            run_end - run_start >= MIN_MASK_FRAMES and
            np.any(support_valid & (centers > run_start) & (centers < run_end) &
                   (supports[:, 0] >= run_start) & (supports[:, 1] < run_end))
            for run_start, run_end in runs
        )
        if int(valid.sum()) >= MIN_VALID_FRAMES and has_maskable_output:
            eligible.append(index)
    return eligible


def adaptation_samples(calls, seed: int = 0) -> List[tuple]:
    """Return two sampled ``(call_index, t)`` prefixes per eligible call, in deterministic shuffled order.

    Prefix lengths are sampled from ``earliest_eligible_utterance + 1`` through the call length, so every returned
    prefix contains at least one eligible utterance. The selected utterance itself is chosen independently and
    deterministically by ``AdaptationDataset`` from eligible indices within that prefix.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for call_index, call in enumerate(calls):
        eligible = _eligible_utterances(call)
        if not eligible:
            continue
        first_t = eligible[0] + 1
        n_utterances = len(call.texts)
        for _ in range(2):
            t = int(rng.integers(first_t, n_utterances + 1))
            samples.append((call_index, t))
    if samples:
        order = rng.permutation(len(samples))
        samples = [samples[int(index)] for index in order]
    return samples


def _transcript_pair_id(text: str) -> int:
    """Stable nonnegative 63-bit identity for duplicate-normalized transcripts."""
    normalized = " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=8, person=b"dcc-pair").digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def _tokenize_utterance(tokenizer, text: str):
    enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    ids = [int(token) for token in enc["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in enc["offset_mapping"]]
    if len(ids) != len(offsets):
        raise ValueError("tokenizer input_ids and offset_mapping have different lengths")
    words = _word_spans(text)
    word_tokens = [[] for _ in words]
    token_word = [0] * len(ids)
    for token_index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        token_word[token_index] = 1
        for word_index, (word_start, word_end) in enumerate(words):
            if start < word_end and end > word_start:
                word_tokens[word_index].append(token_index)
    usable_words = [tokens for tokens in word_tokens if tokens]
    return ids, offsets, token_word, usable_words


def _aut_output_timeline(mel_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact AuT output centers and inclusive local-convolution supports on the mel-frame timeline.

    The three kernel-3, stride-2, padding-1 convolutions have an 8-frame jump and 15-frame receptive field.
    AuT processes separate chunks of at most 100 mel frames, so centers restart at each chunk boundary; receptive
    fields are clipped at that chunk's and the utterance's edges.
    """
    centers, supports = [], []
    for chunk_start in range(0, mel_len, MEL_HZ):
        chunk_end = min(chunk_start + MEL_HZ, mel_len)
        chunk_length = chunk_end - chunk_start
        for local_index in range(aut_frames(chunk_length)):
            center = chunk_start + 8 * local_index
            centers.append(center)
            supports.append((max(chunk_start, center - 7), min(chunk_end - 1, center + 7)))
    return np.asarray(centers, dtype=np.int64), np.asarray(supports, dtype=np.int64).reshape(-1, 2)


def _sample_audio_spans(valid: np.ndarray, centers: np.ndarray, supports: np.ndarray,
                        rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Select disjoint 200–600 ms spans covering about 30% of valid mel frames."""
    valid_count = int(valid.sum())
    runs = _clean_runs(valid)
    support_valid = np.asarray([valid[start:end + 1].all() for start, end in supports], dtype=bool)
    target_centers = centers[support_valid]
    target_supports = supports[support_valid]
    if valid_count < MIN_VALID_FRAMES or not len(target_centers):
        raise ValueError("selected utterance has insufficient non-overlap audio for an audio mask")
    goal = min(valid_count - 1, max(MIN_MASK_FRAMES, int(round(0.30 * valid_count))))
    free_runs = list(runs)
    spans = []
    masked_count = 0

    def span_options(duration):
        options = []
        for run_start, run_end in free_runs:
            for start in range(run_start, run_end - duration + 1):
                end = start + duration
                first = int(np.searchsorted(target_centers, start, side="right"))
                last = int(np.searchsorted(target_centers, end, side="left"))
                if any(target_supports[i, 0] >= start and target_supports[i, 1] < end
                       for i in range(first, last)):
                    options.append((start, end, run_start, run_end))
        return options

    while goal - masked_count >= MIN_MASK_FRAMES:
        remaining = goal - masked_count
        duration = int(rng.integers(MIN_MASK_FRAMES, min(MAX_MASK_FRAMES, remaining) + 1))
        options = span_options(duration)
        if not options:
            # Try shorter spans down to the required 200 ms before declaring this utterance unusable.
            for shorter in range(duration - 1, MIN_MASK_FRAMES - 1, -1):
                options = span_options(shorter)
                if options:
                    duration = shorter
                    break
        if not options:
            break
        start, end, containing_start, containing_end = options[int(rng.integers(len(options)))]
        spans.append((start, end))
        masked_count += end - start
        free_runs.remove((containing_start, containing_end))
        if containing_start < start:
            free_runs.append((containing_start, start))
        if end < containing_end:
            free_runs.append((end, containing_end))
        free_runs.sort()
    if not spans:
        raise ValueError("could not place a fully masked AuT receptive field")
    return spans


def _load_feature_extractor(aut_input: str = "wideband"):
    return feature_extractor(aut_input)


def estimate_mask_mean(calls, tokenizer, wav_dir: str, max_utterances: int = 128,
                       aut_input: str = "wideband") -> np.ndarray:
    """Estimate fixed per-channel Whisper log-mel means from at most ``max_utterances`` fit utterances.

    Sampling is deterministic and evenly spread over metadata-eligible utterances. Overlap frames are omitted from
    the statistics, matching the audio supplied to the student, in the student's log-mel (``aut_input``).
    ``tokenizer`` is accepted to share the trainer's data-preparation signature; channel statistics depend on fit
    audio only.
    """
    del tokenizer
    if max_utterances <= 0:
        raise ValueError("max_utterances must be positive")
    candidates = [(ci, ui) for ci, call in enumerate(calls) for ui in _eligible_utterances(call)]
    if not candidates:
        raise ValueError("no eligible fit utterances available to estimate the audio mask mean")
    count = min(max_utterances, len(candidates))
    selected_indices = np.linspace(0, len(candidates) - 1, num=count, dtype=np.int64)
    selected = [candidates[int(index)] for index in selected_indices]
    fe = _load_feature_extractor(aut_input)
    waveform_by_call = {}
    total = np.zeros(MEL_BINS, dtype=np.float64)
    frame_count = 0
    for call_index, utterance_index in selected:
        call = calls[call_index]
        if call_index not in waveform_by_call:
            waveform_by_call[call_index] = load_waveform(os.path.join(wav_dir, call.stem + ".wav"))
        start, end = _span_values(call, utterance_index)
        wav = _zero_waveform_overlaps(waveform_by_call[call_index], call.spans, utterance_index)
        mel = utterance_logmels(wav, [{"startAt": start, "endAt": end}], fe)[0]
        if mel is None:
            continue
        overlap = _mel_overlap_mask(call.spans, utterance_index, mel.shape[1])
        usable = ~overlap
        if usable.any():
            total += mel[:, usable].sum(axis=1, dtype=np.float64)
            frame_count += int(usable.sum())
    if frame_count == 0:
        raise ValueError("sampled fit utterances contain no usable non-overlap log-mel frames")
    return (total / frame_count).astype(np.float32)


class AdaptationDataset(Dataset):
    """One eligible utterance per sampled prefix, with deterministic text/audio corruption.

    The teacher target (``clean_feats``) is always the wideband log-mel the original AuT was trained on; the student
    input (``feats``) uses ``aut_input``. Both have the same frames (audio_cache.feature_extractor)."""

    def __init__(self, calls, samples, tokenizer, wav_dir: str, seed: int = 0, epoch: int = 0,
                 mask_mean=None, sample_offset: int = 0, text_prefix: str = "", aut_input: str = "wideband"):
        """text_prefix is prepended before tokenization (the Qwen stream recipe tokenizes " " + text)."""
        self.calls = calls
        self.samples = samples
        self.tokenizer = self.tok = tokenizer
        self.wav_dir = wav_dir
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.sample_offset = int(sample_offset)
        self.text_prefix = str(text_prefix)
        self.aut_input = aut_input
        self._eligible = [_eligible_utterances(call) for call in calls]
        if mask_mean is None:
            mask_mean = np.zeros(MEL_BINS, dtype=np.float32)
        mean = torch.as_tensor(mask_mean, dtype=torch.float32).detach().cpu().reshape(-1)
        if mean.numel() != MEL_BINS or not torch.isfinite(mean).all():
            raise ValueError(f"mask_mean must contain {MEL_BINS} finite per-channel values")
        self.mask_mean = mean
        self._mask_mean_np = mean.numpy()
        self._fe = {}

    def __len__(self):
        return len(self.samples)

    def _rng(self, sample_index: int) -> np.random.Generator:
        absolute_index = int(sample_index) + self.sample_offset
        seed_words = [self.seed & 0xFFFFFFFF, self.epoch & 0xFFFFFFFF, absolute_index & 0xFFFFFFFF]
        return np.random.default_rng(np.random.SeedSequence(seed_words))

    def _mel(self, call, utterance_index: int, aut_input: str = "wideband") -> np.ndarray:
        if aut_input not in self._fe:
            self._fe[aut_input] = _load_feature_extractor(aut_input)
        wav = load_waveform(os.path.join(self.wav_dir, call.stem + ".wav"))
        wav = _zero_waveform_overlaps(wav, call.spans, utterance_index)
        start, end = _span_values(call, utterance_index)
        mel = utterance_logmels(wav, [{"startAt": start, "endAt": end}], self._fe[aut_input])[0]
        if mel is None:
            raise ValueError(f"{call.stem} utterance {utterance_index + 1} is too short for Whisper log-mels")
        return np.ascontiguousarray(mel.T, dtype=np.float32)

    def __getitem__(self, sample_index: int):
        call_index, t = self.samples[sample_index]
        call_index, t = int(call_index), int(t)
        if not (0 <= call_index < len(self.calls)):
            raise IndexError(f"invalid call index {call_index}")
        call = self.calls[call_index]
        if not (1 <= t <= len(call.texts)):
            raise ValueError(f"invalid prefix length {t} for call {call.stem}")
        candidates = [index for index in self._eligible[call_index] if index < t]
        if not candidates:
            raise ValueError(f"sample ({call_index}, {t}) contains no eligible utterance")
        rng = self._rng(sample_index)
        utterance_index = int(candidates[int(rng.integers(len(candidates)))])
        text = str(call.texts[utterance_index])
        pair_id = _transcript_pair_id(text)
        ids, _, token_utt, word_tokens = _tokenize_utterance(self.tokenizer, self.text_prefix + text)
        if len(word_tokens) < 2:
            raise ValueError(f"{call.stem} utterance {utterance_index + 1} has fewer than two tokenized words")
        text_mask_token_id = self.tokenizer.mask_token_id
        if text_mask_token_id is None:
            raise ValueError("tokenizer must define mask_token_id")
        mode = int(rng.choice(3, p=(0.4, 0.4, 0.2)))  # 0=text, 1=audio, 2=both
        text_labels = np.full(len(ids), -100, dtype=np.int64)
        if mode in (0, 2):
            target_word_count = min(len(word_tokens) - 1, max(1, int(round(0.20 * len(word_tokens)))))
            chosen_words = rng.choice(len(word_tokens), size=target_word_count, replace=False)
            for word_index in np.asarray(chosen_words).reshape(-1):
                for token_index in word_tokens[int(word_index)]:
                    text_labels[token_index] = ids[token_index]
            if not np.any(text_labels != -100) or np.all(text_labels != -100):
                raise ValueError("whole-word text mask must leave at least one target and one context token")
            ids = list(ids)
            for token_index in np.flatnonzero(text_labels != -100):
                ids[int(token_index)] = int(text_mask_token_id)
        text_visible = np.asarray(
            [(utt > 0 and token != int(text_mask_token_id)) for token, utt in zip(ids, token_utt)],
            dtype=bool,
        )

        clean_feats = self._mel(call, utterance_index)
        overlap = _mel_overlap_mask(call.spans, utterance_index, len(clean_feats))
        valid = ~overlap
        clean_feats[overlap] = 0.0
        audio_centers, audio_supports = _aut_output_timeline(len(clean_feats))
        support_valid = np.asarray([valid[start:end + 1].all() for start, end in audio_supports], dtype=bool)
        runs = _clean_runs(valid)
        has_maskable_output = any(
            run_end - run_start >= MIN_MASK_FRAMES and
            np.any(support_valid & (audio_centers > run_start) & (audio_centers < run_end) &
                   (audio_supports[:, 0] >= run_start) & (audio_supports[:, 1] < run_end))
            for run_start, run_end in runs
        )
        if int(valid.sum()) < MIN_VALID_FRAMES or not has_maskable_output:
            raise ValueError(f"{call.stem} utterance {utterance_index + 1} has insufficient usable audio")
        student_feats = clean_feats.copy() if self.aut_input == "wideband" else self._mel(call, utterance_index,
                                                                                           self.aut_input)
        if student_feats.shape != clean_feats.shape:
            raise ValueError(f"student/teacher log-mel shapes differ: {student_feats.shape} vs {clean_feats.shape}")
        audio_mask = np.zeros(len(audio_centers), dtype=bool)
        mel_mask = np.zeros(len(clean_feats), dtype=bool)
        if mode in (1, 2):
            spans = _sample_audio_spans(valid, audio_centers, audio_supports, rng)
            for start, end in spans:
                mel_mask[start:end] = True
                audio_mask |= (
                    (audio_centers > start) & (audio_centers < end) &
                    (audio_supports[:, 0] >= start) & (audio_supports[:, 1] < end) & support_valid
                )
            if not audio_mask.any() or not (support_valid & ~audio_mask).any():
                raise ValueError("audio masking must provide a full-support target and retain clean audio context")
            student_feats[mel_mask] = self._mask_mean_np
        # Exclude every output whose receptive field touches a masked mel frame.
        audio_valid = support_valid & ~np.asarray(
            [mel_mask[start:end + 1].any() for start, end in audio_supports], dtype=bool
        ) & ~audio_mask
        # Both views hard-mask overlapping dropped-utterance speech before the teacher/student AuT pass.
        student_feats[overlap] = 0.0
        return {
            "input_ids": ids,
            "text_utt": token_utt,
            "text_labels": text_labels,
            "clean_feats": clean_feats,
            "feats": student_feats,
            "audio_mask": audio_mask,
            "text_visible": text_visible,
            "audio_frames": len(audio_centers),
            "mode": mode,
            "call_index": call_index,
            "audio_valid": audio_valid,
            "pair_id": pair_id,
            "utterance_index": utterance_index + 1,
        }


def collate_adaptation(items: List[dict], pad_id: int) -> dict:
    """Pack one AuT sequence per example; audio targets and sample indices follow this exact packed order."""
    if not items:
        raise ValueError("cannot collate an empty adaptation batch")
    batch_size = len(items)
    max_text = max(len(item["input_ids"]) for item in items)
    ids = torch.full((batch_size, max_text), int(pad_id), dtype=torch.long)
    attention = torch.zeros((batch_size, max_text), dtype=torch.long)
    text_utt = torch.zeros((batch_size, max_text), dtype=torch.long)
    text_visible = torch.zeros((batch_size, max_text), dtype=torch.bool)
    text_labels = torch.full((batch_size, max_text), -100, dtype=torch.long)
    mel_lens = torch.tensor([len(item["feats"]) for item in items], dtype=torch.long)
    total_mels = int(mel_lens.sum())
    feats = torch.empty((total_mels, MEL_BINS), dtype=torch.float32)
    clean_feats = torch.empty_like(feats)
    frame_counts = [int(item["audio_frames"]) for item in items]
    max_audio = max(frame_counts)
    audio_utt = torch.zeros((batch_size, max_audio), dtype=torch.long)
    audio_pos = torch.zeros((batch_size, max_audio), dtype=torch.long)
    audio_idx = torch.full((batch_size, max_audio), -1, dtype=torch.long)
    audio_masks = []
    audio_valids = []
    frame_samples = []
    mel_offset = 0
    output_offset = 0
    for sample_index, item in enumerate(items):
        text_len = len(item["input_ids"])
        ids[sample_index, :text_len] = torch.as_tensor(item["input_ids"], dtype=torch.long)
        attention[sample_index, :text_len] = 1
        text_utt[sample_index, :text_len] = torch.as_tensor(item["text_utt"], dtype=torch.long)
        text_visible[sample_index, :text_len] = torch.as_tensor(item["text_visible"], dtype=torch.bool)
        text_labels[sample_index, :text_len] = torch.as_tensor(item["text_labels"], dtype=torch.long)
        mel_len = int(mel_lens[sample_index])
        feats[mel_offset:mel_offset + mel_len] = torch.as_tensor(item["feats"], dtype=torch.float32)
        clean_feats[mel_offset:mel_offset + mel_len] = torch.as_tensor(item["clean_feats"], dtype=torch.float32)
        count = frame_counts[sample_index]
        audio_utt[sample_index, :count] = 1
        audio_pos[sample_index, :count] = torch.arange(count, dtype=torch.long).clamp_max(511)
        audio_idx[sample_index, :count] = torch.arange(output_offset, output_offset + count, dtype=torch.long)
        audio_mask = torch.as_tensor(item["audio_mask"], dtype=torch.bool)
        if audio_mask.numel() != count:
            raise ValueError("audio_mask length does not match AuT output frames")
        audio_masks.append(audio_mask)
        audio_valid = torch.as_tensor(item["audio_valid"], dtype=torch.bool)
        if audio_valid.numel() != count:
            raise ValueError("audio_valid length does not match AuT output frames")
        audio_valids.append(audio_valid)
        frame_samples.append(torch.full((count,), sample_index, dtype=torch.long))
        mel_offset += mel_len
        output_offset += count
    x = {
        "input_ids": ids,
        "attention_mask": attention,
        "text_utt": text_utt,
        "text_visible": text_visible,
        "audio_utt": audio_utt,
        "audio_pos": audio_pos,
        "feats": feats,
        "feat_lens": mel_lens,
        "audio_idx": audio_idx,
    }
    return {
        "x": x,
        "text_labels": text_labels,
        "clean_feats": clean_feats,
        "audio_mask": torch.cat(audio_masks),
        "frame_sample": torch.cat(frame_samples),
        "audio_valid": torch.cat(audio_valids),
        "pair_ids": torch.tensor([item["pair_id"] for item in items], dtype=torch.long),
        "modes": torch.tensor([item["mode"] for item in items], dtype=torch.long),
    }
