"""Build assets/qwen38_nf4 from the public Qwen/Qwen3.8-27B checkpoint (revision 37561816).

The runtime uses only the language model of that checkpoint, quantized to NF4 (double quant, bf16 compute) with the
vision tower and lm_head dropped. NF4 quantization of a bf16 tensor is deterministic, so the language model is
quantized once here and saved as it is, 4-bit; the runtime loads these exact weights instead of the 52 GB bf16
original. Tokenizer and chat-template files are copied unchanged.

    python convert_qwen38_nf4.py --src <Qwen3.8-27B snapshot dir> --out assets/qwen38_nf4
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "generation_config.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    full = AutoModelForImageTextToText.from_pretrained(a.src, quantization_config=bnb, dtype=torch.bfloat16,
                                                       device_map={"": "cuda:0"}, attn_implementation="sdpa",
                                                       local_files_only=True)
    text = full.model.language_model
    # the quantizer is attached to the top-level model; the saved text model must carry it to load back as NF4
    text.hf_quantizer, text.is_quantized = full.hf_quantizer, True
    text.config.quantization_config = full.config.quantization_config
    text.save_pretrained(a.out, safe_serialization=True, max_shard_size="4GB")
    for name in TOKENIZER_FILES:
        if (a.src / name).exists():
            shutil.copyfile(a.src / name, a.out / name)
    print("SAVED", a.out, sum(f.stat().st_size for f in a.out.iterdir()) / 2**30, "GiB")


if __name__ == "__main__":
    main()
