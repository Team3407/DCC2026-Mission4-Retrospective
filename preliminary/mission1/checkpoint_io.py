"""Read/write one schema34 checkpoint file without changing model payload bytes.

The .pt/.pth/.ckpt file contains primitive dictionaries and byte strings saved
by torch.save. Configs, normalization statistics and all three model branches
are stored together. A ZIP or extracted legacy checkpoint remains supported.
"""
from pathlib import Path
import hashlib
import zipfile
import json

FORMAT = "dcc_m1_schema34_payload_v1"
MAX_BYTES = 2 * 1024**3
PROTOCOL = "protocol/m1_wavlm_maskdrop_trim10_titanet_fusion_protocol_20260920.json"
MEMBERS = {"manifest.json", PROTOCOL, "titanet/encoder/titanet_finetuned.nemo", "titanet/head/linear.npz"}
for branch in ("wavlm", "mask_drop"):
    MEMBERS.update({f"{branch}/ssl/config.json", f"{branch}/ssl/preprocessor_config.json",
                    f"{branch}/ssl/model.safetensors", f"{branch}/head/linear.npz"})


def _check(files):
    if not isinstance(files, dict) or set(files) != MEMBERS:
        raise ValueError("checkpoint must contain the exact schema34 model/config/head/manifest members")
    if not all(isinstance(v, bytes) for v in files.values()) or sum(len(v) for v in files.values()) > MAX_BYTES:
        raise ValueError("checkpoint payload type/size is invalid")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _manifest(data):
    from m1_schema34 import BATCH_SIZE, FUSION_WEIGHTS, THRESHOLD
    manifest = json.loads(data)
    if (manifest.get("schema_version") != 34 or manifest.get("threshold") != THRESHOLD
            or manifest.get("deployment_batch_size") != BATCH_SIZE
            or manifest.get("ensemble_weights") != list(FUSION_WEIGHTS)):
        raise ValueError("manifest differs from the fixed schema34 contract")


def load_checkpoint(path: Path, workdir: Path) -> Path:
    """Return an extracted model root. No model inference occurs here."""
    if path.is_dir():
        if not all((path / name).is_file() for name in MEMBERS):
            raise ValueError("checkpoint folder has missing payload members")
        _manifest((path / "manifest.json").read_bytes())
        return path
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("checkpoint file missing or exceeds the supported size")
    if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        import torch
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
                    raise ValueError("serialized checkpoint exceeds the supported size")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != FORMAT:
            raise ValueError("use export_checkpoint.py to create a packed schema34 checkpoint; raw epoch checkpoints are not this format")
        files = payload.get("files")
        _check(files)
        if payload.get("sha256") != {name: _digest(data) for name, data in files.items()}:
            raise ValueError("checkpoint payload SHA mismatch")
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(MEMBERS) or set(names) != MEMBERS or sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
                raise ValueError("ZIP must have the exact schema34 members at its root")
            files = {name: archive.read(name) for name in names}
        _check(files)
    else:
        raise ValueError("supported checkpoint formats: .pt, .pth, .ckpt, legacy ZIP or folder")
    _manifest(files["manifest.json"])
    # Names are from the exact allowlist, so extraction cannot traverse out of workdir.
    for name, data in files.items():
        destination = workdir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return workdir


def export_checkpoint(folder: Path, output: Path):
    """Serialize the already prepared schema34 model folder. Does not train."""
    import os
    import torch
    if output.exists() or output.suffix.lower() not in {".pt", ".pth", ".ckpt"}:
        raise ValueError("use a new .pt/.pth/.ckpt output file")
    files = {name: (folder / name).read_bytes() for name in MEMBERS}
    _check(files)
    _manifest(files["manifest.json"])
    payload = {"format": FORMAT, "files": files, "sha256": {name: _digest(data) for name, data in files.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + f".{os.getpid()}.partial")
    torch.save(payload, partial)
    os.replace(partial, output)
