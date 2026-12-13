import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from m2w2v.data import RoleAudioDataset, Utterance, discover_utterances, validate_disjoint_calls


def _make_split(root: Path) -> None:
    wav_dir = root / "train" / "wav"
    label_dir = root / "train" / "label"
    wav_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    waveform = np.linspace(-0.5, 0.5, 8_000, dtype=np.float32)
    sf.write(wav_dir / "call.wav", waveform, 8_000, subtype="PCM_16")
    (label_dir / "call.json").write_text(
        json.dumps(
            {
                "utterances": [
                    {"startAt": 100, "endAt": 600, "speaker": 0, "text": "unused"},
                    {"startAt": 600, "endAt": 900, "speaker": 1, "text": "unused"},
                ]
            }
        ),
        encoding="utf-8",
    )


def test_discovers_and_slices_utterances_without_text(tmp_path: Path) -> None:
    _make_split(tmp_path)
    items = discover_utterances(tmp_path, "train")

    assert len(items) == 2
    assert items[0].audio_file == "call.wav"
    assert items[0].label == 0
    assert not hasattr(items[0], "text")

    dataset = RoleAudioDataset(
        items,
        target_sample_rate=16_000,
        min_duration_seconds=0.25,
        max_duration_seconds=6.0,
        crop="center",
    )
    first = dataset[0]
    assert first["labels"] == 0
    assert first["waveform"].dtype == np.float32
    assert abs(first["waveform"].shape[0] - 8_000) <= 2


def test_short_utterance_is_zero_padded_not_repeated(tmp_path: Path) -> None:
    _make_split(tmp_path)
    items = discover_utterances(tmp_path, "train")
    dataset = RoleAudioDataset(
        [items[1]],
        target_sample_rate=16_000,
        min_duration_seconds=0.5,
        max_duration_seconds=6.0,
        crop="center",
    )
    waveform = dataset[0]["waveform"]

    assert waveform.shape == (8_000,)
    assert np.count_nonzero(waveform[:1_500]) == 0
    assert np.count_nonzero(waveform[-1_500:]) == 0


def test_rejects_call_overlap_between_train_and_test(tmp_path: Path) -> None:
    duplicate = Utterance("same.wav", tmp_path / "same.wav", 0, 1000, 0)

    with pytest.raises(ValueError, match="Train/test call overlap"):
        validate_disjoint_calls([duplicate], [duplicate])
