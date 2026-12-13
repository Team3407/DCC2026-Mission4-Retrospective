"""학습 산출물 + 공개 사전학습 모델 → 제출 체크포인트 파일 하나(--ckpt_path).

체크포인트 = 무압축 tar 한 파일
  bundle.pt   학습한 가중치 전부: F1·F2 전체, F3b LoRA+헤드, AUX LoRA seed 0·1+헤드, 정지 분류기(HGB 6개),
              결합 무게, KLUE·Qwen 토크나이저, 묶인 Qwen 파일 목록(sha256)
  models/Qwen__Qwen3-1.7B-Base/   F3b 본체 (원본 파일 그대로)
  models/Qwen__Qwen3-8B-Base-nf4/ AUX 본체: 원본(sha256 확인)을 학습·추론과 같은 설정(NF4·이중 양자화)으로
                                  미리 4비트 변환해 저장 (16GB → 4.5GB, 실행 시 변환과 비트 단위 같음).
                                  AUX는 본체(AutoModel)만 쓰므로 lm_head는 들어가지 않는다.
                                  --aux-original이면 원본 그대로 models/Qwen__Qwen3-8B-Base/

두 단계 (학습 산출물과 모델 파일이 다른 곳에 있어도 되게):
  1) bundle : 학습 산출물 → bundle.pt
     python build_submit_ckpt.py bundle --run <재현 실행 폴더> --aux-lora <seed0 lora> <seed1 lora> \\
         --models-root <학습 때 모델 폴더> --out bundle.pt
  2) pack   : bundle.pt + Qwen 두 폴더 → 제출 파일 (파일별 sha256이 학습 때 기록과 같아야 묶는다; NF4 변환은 GPU 필요)
     python build_submit_ckpt.py pack --bundle bundle.pt --models-root <모델 폴더> --out dcc_m4_submit.ckpt
"""
import argparse
import hashlib
import io
import json
import tarfile
from datetime import datetime
from pathlib import Path

F3_PROMPT = ("다음은 119 구급 신고 전화의 대화 전사다. 환자의 증상을 판단한다. "
             "증상 후보: 고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란.\n대화:")
BASES = {"f3": "Qwen__Qwen3-1.7B-Base", "aux": "Qwen__Qwen3-8B-Base"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


def tar_bytes(d: Path, names):
    """토크나이저 파일들을 tar 바이트로(bundle.pt 안에 넣음)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for n in names:
            if (d / n).is_file():
                t.add(d / n, arcname=n)
    return buf.getvalue()


def lora(d: Path):
    import torch
    from safetensors.torch import load_file
    cfg = json.loads((d / "adapter_config.json").read_text())
    return {"lora_config": {k: cfg[k] for k in ("r", "lora_alpha", "lora_dropout")},
            "lora_state": load_file(str(d / "adapter_model.safetensors")),
            "head": torch.load(d / "head.pt", map_location="cpu", weights_only=True)}


def base_info(models_root: Path, name: str):
    """학습 때 쓴 Qwen 본체의 커밋과 파일별 sha256(_MANIFEST.json) — pack 단계에서 대조."""
    man = json.loads((models_root / "_MANIFEST.json").read_text())[name]
    return {"hf_id": man["hf_id"], "revision": man["revision_resolved"], "dir": name,
            "files": {f["name"]: f["sha256"] for f in man["files"]}}


def cmd_bundle(a):
    import joblib
    import torch
    f1p = a.f1 or a.run / "f1/3_prefix/final.pt"
    f2p = a.f2 or a.run / "f2/train/seed0.pt"
    f3d = a.f3 or a.run / "f3b/lora_ep2"
    hp = a.halt or a.run / "halt/halt_model.joblib"
    f1 = torch.load(f1p, map_location="cpu", weights_only=True)
    assert f1["format"] == "hx_v1" and f1["n_out"] == 9
    meta = f1p.parent / "hx_meta.json"
    klue_tok = Path(json.loads(meta.read_text())["tokenizer_dir"]) if meta.is_file() else f1p.parent / "tokenizer"
    if not (klue_tok / "tokenizer.json").is_file():      # 학습 서버 절대경로가 기록된 경우: 실행 폴더에 저장된 토크나이저 사본
        klue_tok = f1p.parent / "tokenizer"
    f2 = torch.load(f2p, map_location="cpu", weights_only=False)
    assert f2["head"] == "laat"
    f2_cfg = json.loads((a.f2_encoder_config or Path(f2["model"]) / "config.json").read_text())   # F2 인코더(F1 TAPT 결과) 구조
    halt = joblib.load(hp)
    assert halt["n_features"] == 99, "AUX 80열을 포함한 정지 모델이어야 한다"
    f3cfg = json.loads((f3d.parent / "config.json").read_text()) if (f3d.parent / "config.json").is_file() else {}
    toks = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json"]
    bundle = {
        "format": "dcc_m4_submit_v2", "name": a.name, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "symptoms": ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"],
        "mix_weights": (0.5, 0.2, 0.3),
        "klue_tokenizer": tar_bytes(klue_tok, toks),
        "qwen_tokenizer": tar_bytes(a.models_root / BASES["f3"], toks),   # 1.7B·8B 토크나이저 파일 동일
        "f1": {"config": f1["config"], "state": f1["model_state"], "max_length": f1["max_length"]},
        "f2": {"config": f2_cfg, "state": f2["state"], "att_dim": f2["att_dim"], "maxlen": f2["maxlen"], "labels": f2["labels"]},
        "f3": {**lora(f3d), "base": base_info(a.models_root, BASES["f3"]),
               "prompt": f3cfg.get("prompt", F3_PROMPT), "sep": f3cfg.get("sep", "\n"), "maxlen": int(f3cfg.get("maxlen", 1024))},
        "aux": {"seeds": [lora(d) for d in a.aux_lora], "base": base_info(a.models_root, BASES["aux"]), "maxlen": 1024},
        "halt": {"models": halt["models"], "n_features": halt["n_features"], "config": halt["config"]},
        "sources": {str(p): sha256(p) for p in [f1p, f2p, f3d / "adapter_model.safetensors", hp,
                                                 *[d / "adapter_model.safetensors" for d in a.aux_lora]]},
    }
    assert bundle["f3"]["prompt"] == F3_PROMPT and bundle["f3"]["sep"] == "\n", "F3b 설정(지시문·줄바꿈) 확인"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, a.out)
    print(f"{a.out}: {a.out.stat().st_size / 2**30:.2f} GiB, sha256 {sha256(a.out)}")
    for k, v in bundle["sources"].items():
        print(f"  {v[:16]}  {k}")


def quantize_nf4(src: Path, out: Path):
    """원본 8B → NF4 저장 (추론 코드 dcc_m4_model.Engine의 실행 시 양자화와 같은 설정).
    저장본을 다시 적재해 실행 시 양자화 결과와 텐서별 비트 단위로 같은지 확인한다."""
    import torch
    from transformers import AutoModel, BitsAndBytesConfig
    assert torch.cuda.is_available(), "NF4 변환은 GPU(bitsandbytes)가 필요하다 (--aux-original로 원본 묶기 가능)"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    m = AutoModel.from_pretrained(src, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True)
    m.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
    ref = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    del m
    torch.cuda.empty_cache()
    m = AutoModel.from_pretrained(out, dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True)
    got = m.state_dict()
    assert set(got) == set(ref), set(got) ^ set(ref)
    u8 = lambda t: t.contiguous().view(torch.uint8)
    for k, v in ref.items():
        w = got[k].detach().cpu()
        assert v.dtype == w.dtype and v.shape == w.shape and torch.equal(u8(v), u8(w)), f"NF4 저장본 불일치: {k}"
    del m
    torch.cuda.empty_cache()
    print(f"  NF4 변환·재적재 확인: 텐서 {len(ref)}개 비트 단위 같음")


def cmd_pack(a):
    import torch
    b = torch.load(a.bundle, map_location="cpu", weights_only=False, mmap=True)
    assert b["format"] == "dcc_m4_submit_v2"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as t:
        t.add(a.bundle, arcname="bundle.pt")
        for part in ("f3", "aux"):
            info = b[part]["base"]
            d = a.models_root / info["dir"]
            for name, want in sorted(info["files"].items()):
                got = sha256(d / name)
                assert got == want, f"{info['dir']}/{name} sha256 불일치 (학습 때 {want[:12]}…, 지금 {got[:12]}…)"
                if not (part == "aux" and not a.aux_original):
                    t.add(d / name, arcname=f"models/{info['dir']}/{name}")
            print(f"  {info['dir']} @ {info['revision'][:8]}: 파일 {len(info['files'])}개 sha256 일치")
            if part == "aux" and not a.aux_original:
                import tempfile
                with tempfile.TemporaryDirectory(dir=a.out.parent) as td:
                    q = Path(td) / (info["dir"] + "-nf4")
                    quantize_nf4(d, q)
                    if (d / "LICENSE").is_file():           # 공개 모델 라이선스(Apache-2.0) 함께 배포
                        (q / "LICENSE").write_bytes((d / "LICENSE").read_bytes())
                    files = sorted(f.name for f in q.iterdir() if f.is_file())
                    man = {"source": {"dir": info["dir"], "revision": info["revision"], "files_sha256_verified": len(info["files"])},
                           "quantization": "bitsandbytes NF4, double quant, compute bf16 (AutoModel, lm_head 없음)",
                           "files": {f: sha256(q / f) for f in files}}
                    (q / "NF4_MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
                    for f in files + ["NF4_MANIFEST.json"]:
                        t.add(q / f, arcname=f"models/{q.name}/{f}")
                print(f"  → models/{info['dir']}-nf4/ 로 묶음 (파일 {len(files)}개)")
    tmp.replace(a.out)
    print(f"{a.out}: {a.out.stat().st_size / 2**30:.2f} GiB, sha256 {sha256(a.out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bundle", help="학습 산출물 → bundle.pt")
    p.add_argument("--run", type=Path, help="재현 프로젝트 실행 폴더(f1/, f2/, f3b/, halt/)")
    p.add_argument("--f1", type=Path, help="F1 final.pt (기본 <run>/f1/3_prefix/final.pt)")
    p.add_argument("--f2", type=Path, help="F2 seed0.pt (기본 <run>/f2/train/seed0.pt)")
    p.add_argument("--f3", type=Path, help="F3b LoRA 폴더 (기본 <run>/f3b/lora_ep2)")
    p.add_argument("--halt", type=Path, help="halt_model.joblib (기본 <run>/halt/halt_model.joblib)")
    p.add_argument("--f2-encoder-config", type=Path, help="F2 인코더 config.json (기본: F2 체크포인트에 기록된 TAPT 폴더)")
    p.add_argument("--aux-lora", type=Path, nargs=2, required=True, help="AUX LoRA seed 0, 1 (정지 분류기 학습에 쓴 AUX와 같은 것)")
    p.add_argument("--models-root", type=Path, required=True, help="학습 때 쓴 모델 폴더(_MANIFEST.json)")
    p.add_argument("--name", default="dcc-m4-4-2")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_bundle)
    p = sub.add_parser("pack", help="bundle.pt + Qwen 본체 → 제출 체크포인트 파일 하나")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--models-root", type=Path, required=True, help="Qwen__Qwen3-1.7B-Base, Qwen__Qwen3-8B-Base가 있는 폴더")
    p.add_argument("--aux-original", action="store_true", help="AUX 8B를 NF4로 미리 변환하지 않고 원본(16GB) 그대로 묶기")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_pack)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
