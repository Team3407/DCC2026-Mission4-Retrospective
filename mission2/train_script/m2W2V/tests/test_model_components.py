from pathlib import Path

import pytest
import torch

from m2w2v.modeling import (
    MaskedAttentiveStatisticsPooling,
    W2VBertForRoleClassification,
    map_upstream_sv_state_dict,
)


def test_missing_local_sv_checkpoint_fails_before_model_download(tmp_path: Path) -> None:
    missing = tmp_path / "model_lmft_0.14.pth"

    with pytest.raises(FileNotFoundError, match="Remove the model.sv_checkpoint.path override"):
        W2VBertForRoleClassification.from_initial_checkpoint(
            base_model_name="not-used-for-missing-local-checkpoint",
            initialization="sv_lmft",
            sv_checkpoint_path=missing,
            sv_checkpoint_repo_id="not-used",
            sv_checkpoint_filename=missing.name,
            adapter_dim=16,
            embedding_dim=16,
            classifier_hidden_dim=8,
            classifier_dropout=0.1,
            freeze_backbone=True,
            freeze_sv_frontend=True,
        )


def test_upstream_checkpoint_key_mapping_excludes_arcface() -> None:
    tensor = torch.ones(1)
    mapped = map_upstream_sv_state_dict(
        {
            "front.encoder.encoder.layers.0.weight": tensor,
            "adapter_layers.0.0.weight": tensor,
            "pooling.attention.0.weight": tensor,
            "bottleneck.weight": tensor,
            "classifier.weight": tensor,
        }
    )

    assert "backbone.encoder.layers.0.weight" in mapped
    assert "adapter_layers.0.0.weight" in mapped
    assert "pooling.attention.0.weight" in mapped
    assert "bottleneck.weight" in mapped
    assert "classifier.weight" not in mapped


def test_masked_pooling_ignores_padded_frames() -> None:
    torch.manual_seed(0)
    pooling = MaskedAttentiveStatisticsPooling(input_dim=4, hidden_dim=2).eval()
    valid = torch.randn(1, 3, 4)
    padded = torch.cat([valid, torch.full((1, 2, 4), 100.0)], dim=1)

    expected = pooling(valid, torch.ones(1, 3, dtype=torch.long))
    actual = pooling(padded, torch.tensor([[1, 1, 1, 0, 0]]))

    torch.testing.assert_close(actual, expected)
