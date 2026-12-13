"""Pack an already trained schema34 folder into one .pt file; never retrain."""
import argparse
from pathlib import Path
from checkpoint_io import export_checkpoint

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint_dir, args.output)
    print(f"saved {args.output}")
