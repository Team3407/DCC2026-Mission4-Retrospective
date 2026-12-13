"""M1 WavLM-SV fine-tune — 신고자 구간만, 성별 이진 분류.

frozen x-vector가 화자 식별용으로 학습된 표현이라 F0 전형에서 벗어난 화자를
위해 조정된 적이 없다는 진단에서 나온 실험이다. conv feature encoder는 동결하고
transformer와 TDNN head만 학습한다.

규칙: 특징 경로에 speaker==1 구간의 오디오만 들어간다. 라벨은 head 학습에만 쓴다.
Validation은 early stopping / best checkpoint 선정에만 쓴다 (대회 규정 허용 범위).
"""
import argparse, json, os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
from torch import nn
from transformers import WavLMForXVector
from src.loaders import load_m1_feature_segments, preprocess_m1
from src.audio import decode_wav
from src.ssl_utils import MIN_XVECTOR_SAMPLES, prepare_ssl_batch

SAMPLE_RATE = 8000
MODEL = "microsoft/wavlm-base-plus-sv"


class Gender(nn.Module):
    def __init__(self, freeze_feature_encoder: bool = True, model_name: str = MODEL) -> None:
        super().__init__()
        self.ssl = WavLMForXVector.from_pretrained(model_name, local_files_only=True)
        if freeze_feature_encoder:
            self.ssl.freeze_feature_encoder()
        self.head = nn.Linear(self.ssl.config.xvector_output_dim, 1)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # WavLM-SV's weighted layer sum requires every hidden state.  Pass this
        # at the call site instead of relying on version-sensitive config
        # propagation inside transformers.
        emb = self.ssl(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        ).embeddings
        return self.head(emb).squeeze(-1)


def split_chunks(wave: np.ndarray, chunk: int) -> list[np.ndarray]:
    """고정 길이 청크로 나누되, TDNN이 요구하는 최소 길이 미만의 꼬리는 앞 청크에 합친다."""
    pieces = [wave[i: i + chunk] for i in range(0, len(wave), chunk)] or [wave]
    if len(pieces) > 1 and len(pieces[-1]) < MIN_XVECTOR_SAMPLES // 2:
        tail = pieces.pop()
        pieces[-1] = np.concatenate([pieces[-1], tail])
    return pieces


def caller_wave(
    label_path: Path,
    audio_dir: Path,
    separator_samples: int = 0,
) -> np.ndarray:
    """Return caller-only audio, optionally inserting a fixed zero separator.

    ``separator_samples=0`` is the incumbent path and intentionally retains the
    previous concatenation byte-for-byte.  A positive separator is an explicit
    candidate-only preprocessing choice; it never depends on labels other than
    the permitted caller span boundaries.
    """
    if isinstance(separator_samples, bool) or not isinstance(separator_samples, int):
        raise TypeError("separator_samples must be an integer")
    if separator_samples < 0:
        raise ValueError("separator_samples must be non-negative")
    audio = decode_wav(audio_dir / f"{label_path.stem}.wav")
    caller_slices = preprocess_m1(audio, load_m1_feature_segments(label_path))
    if not caller_slices:
        return np.zeros(0, dtype=np.float32)
    if separator_samples == 0:
        return np.concatenate(caller_slices).astype(np.float32)
    separator = np.zeros(separator_samples, dtype=np.float32)
    pieces: list[np.ndarray] = []
    for index, values in enumerate(caller_slices):
        pieces.append(np.asarray(values, dtype=np.float32))
        if index + 1 < len(caller_slices):
            pieces.append(separator)
    return np.concatenate(pieces).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label_dir")
    ap.add_argument("--audio_dir")
    ap.add_argument("--bundle_dir", type=Path)
    ap.add_argument("--split_manifest", default="outputs/split_manifest.json")
    ap.add_argument("--out_dir", default="outputs/checkpoints_m1_ft")
    ap.add_argument("--chunk_seconds", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr_ssl", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    # Default preserves the incumbent exactly.  An SSL-adapted WavLM directory
    # is an explicit alternative input, never inferred from an output path.
    ap.add_argument("--model_name", default=MODEL)
    ap.add_argument("--ssl_adaptation_preflight", type=Path,
                    help="required binding for a local SSL-adapted --model_name directory")
    # Every newly opened experiment is judged on the same full fixed holdout.
    ap.add_argument("--eval_calls", type=int, default=5840)
    ap.add_argument("--smoke", type=int, default=0, help="이 수만큼의 step만 돌려 속도를 잰다")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument(
        "--reevaluate_only", action="store_true",
        help="do not train; evaluate prebuilt epoch checkpoints on the fixed internal valid split",
    )
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.label_dir or not args.audio_dir:
        if args.bundle_dir is None:
            ap.error("provide --bundle_dir or both --label_dir and --audio_dir")
    from src.m1_experiment_common import ExperimentConfig, run_experiment
    args.out_dir = Path(args.out_dir)
    result = run_experiment(args, ExperimentConfig(
        experiment_id="seed_member",
        epochs=args.epochs,
        lr_ssl=args.lr_ssl,
        lr_head=args.lr_head,
    ))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
