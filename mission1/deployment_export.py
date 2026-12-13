"""Export newly trained branches into one inference checkpoint; no scoring/fit."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoConfig, AutoFeatureExtractor, WavLMForXVector
from checkpoint_io import export_checkpoint


def validate_signature(root, signature_path):
    """Check checkpoint producer/consumer parameter shapes before training."""
    root = Path(root)
    initial = next((root / "inputs/hf/hub/models--microsoft--wavlm-base-plus-sv/snapshots").iterdir())
    model = WavLMForXVector(AutoConfig.from_pretrained(initial, local_files_only=True))
    expected = {k: list(v.shape) for k, v in model.state_dict().items()}
    actual = json.loads(Path(signature_path).read_text())
    assert expected == actual, "WavLM training/export runtime parameter layouts differ"
    assert model.config.xvector_output_dim == 512
    print("PASS training/export WavLM layout before GPU training", flush=True)


def run(root):
    root = Path(root)
    target = root / "deployment"
    assert not target.exists(), "deployment output is write-once"
    for branch in ("wavlm", "mask_drop", "titanet"):
        state = json.loads((root / "tmp" / (branch + ".terminal.json")).read_text())
        assert state["status"] == "complete" and state["exit_code"] == 0
    # Each WavLM .pt was generated in this run, then consumed on CPU only.
    initial = next((root / "inputs/hf/hub/models--microsoft--wavlm-base-plus-sv/snapshots").iterdir())
    for branch in ("wavlm", "mask_drop"):
        payload = torch.load(root / "new_run" / branch / "epoch2.pt", map_location="cpu", weights_only=True)
        assert payload["epoch"] == 2 and payload["fit_calls"] == 29200
        state = payload["state_dict"]
        model = WavLMForXVector(AutoConfig.from_pretrained(initial, local_files_only=True))
        model.load_state_dict({k.removeprefix("ssl."): v for k, v in state.items() if k.startswith("ssl.")}, strict=True)
        model.half().save_pretrained(target / branch / "ssl", safe_serialization=True)
        AutoFeatureExtractor.from_pretrained(initial, local_files_only=True).save_pretrained(target / branch / "ssl")
        head = target / branch / "head"
        head.mkdir(parents=True)
        np.savez(head / "linear.npz", weight=state["head.weight"].numpy().astype(np.float64),
                 bias=state["head.bias"].numpy().astype(np.float64))
        del model, payload, state
    titan = target / "titanet"
    (titan / "encoder").mkdir(parents=True)
    (titan / "head").mkdir()
    shutil.copyfile(root / "new_run/titanet/best/titanet_finetuned.nemo", titan / "encoder/titanet_finetuned.nemo")
    shutil.copyfile(root / "new_run/titanet/best/linear_head.npz", titan / "head/linear.npz")
    protocol = "m1_wavlm_maskdrop_trim10_titanet_fusion_protocol_20260920.json"
    (target / "protocol").mkdir()
    shutil.copyfile(root / "deployment_protocol.json", target / "protocol" / protocol)
    (target / "manifest.json").write_text(json.dumps({"schema_version": 34, "mission": 1,
        "threshold": 0.5, "deployment_batch_size": 8, "ensemble_weights": [0.547, 0.1118, 0.3412],
        "official_score": False, "training_run": root.name,
        "target_encoding": "M=0,F=1", "fit_calls": 29200}, ensure_ascii=False, indent=2))
    export_checkpoint(target, root / "checkpoint.pt")
    print(f"Export complete: {root / 'checkpoint.pt'} (accuracy has not been evaluated)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check_signature", type=Path)
    args = parser.parse_args()
    if args.check_signature:
        validate_signature(args.root, args.check_signature)
    else:
        run(args.root)
