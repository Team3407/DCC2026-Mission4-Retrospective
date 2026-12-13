import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "remove_train_test_overlap.py"


def _create_call(data_root: Path, split: str, call_id: str) -> None:
    wav_dir = data_root / split / "wav"
    label_dir = data_root / split / "label"
    wav_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    (wav_dir / f"{call_id}.wav").write_bytes(b"wav")
    (label_dir / f"{call_id}.json").write_text("{}", encoding="utf-8")


def _run_script(data_root: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--data-root", str(data_root), *extra_args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_dry_run_does_not_move_overlap(tmp_path: Path) -> None:
    _create_call(tmp_path, "train", "shared")
    _create_call(tmp_path, "test", "shared")

    result = _run_script(tmp_path)

    assert "Overlapping calls:    1" in result.stdout
    assert "Dry run only" in result.stdout
    assert (tmp_path / "train" / "wav" / "shared.wav").is_file()


def test_apply_moves_only_train_overlap_to_backup(tmp_path: Path) -> None:
    _create_call(tmp_path, "train", "train-only")
    _create_call(tmp_path, "train", "shared")
    _create_call(tmp_path, "test", "shared")
    backup = tmp_path / "backup"

    result = _run_script(tmp_path, "--apply", "--backup-dir", str(backup))

    assert "Moved 1 Train call pairs" in result.stdout
    assert not (tmp_path / "train" / "wav" / "shared.wav").exists()
    assert not (tmp_path / "train" / "label" / "shared.json").exists()
    assert (tmp_path / "train" / "wav" / "train-only.wav").is_file()
    assert (tmp_path / "test" / "wav" / "shared.wav").is_file()
    assert (backup / "wav" / "shared.wav").is_file()
    assert (backup / "label" / "shared.json").is_file()
    assert (backup / "manifest.json").is_file()
