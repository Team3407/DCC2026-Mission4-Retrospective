#!/usr/bin/env python3
"""Move calls duplicated in Test out of Train, preserving a recovery backup."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


def call_files(directory: Path, suffix: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    return {path.stem: path for path in directory.glob(f"*{suffix}") if path.is_file()}


def complete_calls(split_root: Path) -> tuple[set[str], dict[str, Path], dict[str, Path]]:
    wav_files = call_files(split_root / "wav", ".wav")
    label_files = call_files(split_root / "label", ".json")
    complete = wav_files.keys() & label_files.keys()
    return set(complete), wav_files, label_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find call IDs present in both Train and Test. By default this is a dry run; "
            "--apply moves Train copies into a timestamped backup directory."
        )
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--backup-dir",
        type=Path,
        help="Backup destination. Defaults to <data-root>/overlap_backup/<timestamp>.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move overlapping Train WAV/JSON pairs. Without this flag no files change.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    train_root = data_root / args.train_split
    test_root = data_root / args.test_split

    train_calls, train_wavs, train_labels = complete_calls(train_root)
    test_calls, _, _ = complete_calls(test_root)
    overlap = sorted(train_calls & test_calls)

    print(f"Train complete calls: {len(train_calls):,}")
    print(f"Test complete calls:  {len(test_calls):,}")
    print(f"Overlapping calls:    {len(overlap):,}")
    if overlap:
        print("Examples: " + ", ".join(overlap[:10]))

    if not overlap:
        print("Nothing to remove.")
        return 0
    if not args.apply:
        print("Dry run only. Re-run with --apply to move the Train copies into a backup.")
        return 0

    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    backup_root = (
        args.backup_dir.expanduser().resolve()
        if args.backup_dir
        else data_root / "overlap_backup" / timestamp
    )
    backup_wav = backup_root / "wav"
    backup_label = backup_root / "label"
    if backup_root.exists():
        raise FileExistsError(f"Backup destination already exists: {backup_root}")

    backup_wav.mkdir(parents=True)
    backup_label.mkdir(parents=True)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "data_root": str(data_root),
        "train_split": args.train_split,
        "test_split": args.test_split,
        "call_ids": overlap,
    }
    (backup_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for call_id in overlap:
        shutil.move(str(train_wavs[call_id]), backup_wav / train_wavs[call_id].name)
        shutil.move(str(train_labels[call_id]), backup_label / train_labels[call_id].name)

    remaining_train, _, _ = complete_calls(train_root)
    remaining_test, _, _ = complete_calls(test_root)
    remaining_overlap = remaining_train & remaining_test
    if remaining_overlap:
        raise RuntimeError(
            f"Cleanup incomplete: {len(remaining_overlap)} overlapping calls still remain"
        )

    print(f"Moved {len(overlap):,} Train call pairs to: {backup_root}")
    print(f"Remaining Train complete calls: {len(remaining_train):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
