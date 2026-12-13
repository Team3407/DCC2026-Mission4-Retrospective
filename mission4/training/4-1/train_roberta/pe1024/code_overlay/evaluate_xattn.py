"""Evaluate a train_xattn.py run using the fixed-0.5 organizer rules.

1. Save all-prefix single-model probabilities for team dev and Validation.
2. Primary scores: raw p>=0.5 (empty predictions allowed), Platt q>=0.5,
   and first max p>=0.5 after step5 for stopping. Legacy fallback/top-k/0.8
   scores are explicitly noncompliant diagnostics, never submission scores.

    CUDA_VISIBLE_DEVICES=0 python evaluate_xattn.py --run_name rx_x1

Continuation exports (checkpoint only; no fitting):
    python evaluate_xattn.py --run_name <pe-run> --ckpt best.pt --bs 1 --num_workers 2 --overwrite
    python evaluate_xattn.py --run_name <hazard-run> --ckpt final.pt --bs 1 --num_workers 2 --overwrite
Writes ledger dev.npz/val.npz, strict per_call_{dev,val}_41.npz, organizer CSVs and eval_report.json.
Hazard mode also writes aux_dev.npz/aux_valid.npz (shared causal 20-feature format).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset_frame.dcc_dataset import list_stems
from dataset_frame.prefix_dataset import (AccumCallDataset, AudioCallDataset, PrefixDataset, all_prefixes, collate_prefix, concat_feats,
                                          encode_text, load_calls, read_ids, shuffle_donors)
from train_xattn import audio_feature, build_model, predict_accum_calls
from tools.ledger.m4_format import SYMPTOMS, load_probs, load_targets, save_probs
from tools.ledger.m4_metrics import (EvalSet, apply_platt, earliness, fit_platt, halt_conf, macro_f1,
                                   per_call_41, standard, summarize)

SPLITS = {"dev": ("data/train", "train"), "val": ("data/test", "test")}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--dev_ids", default="configs/dataset/team_dev.txt")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true", help="recompute exports from the requested checkpoint")
    return p.parse_args()


@torch.no_grad()
def predict(model, ds, tok, bs, workers, dev):
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                        collate_fn=lambda b: collate_prefix(b, tok.pad_token_id),
                        **({"prefetch_factor": 4} if workers else {}))
    out, t0 = [], time.time()
    for i, b in enumerate(loader):
        x = {k: v.to(dev, non_blocking=True) for k, v in b.items() if k not in ("y", "call", "t")}
        with torch.autocast("cuda", torch.bfloat16):
            out.append(torch.sigmoid(model(**x).float()).cpu().numpy())
        if (i + 1) % 300 == 0:
            print(f"  {(i + 1) * bs}/{len(ds)} prefixes, {(time.time() - t0) / ((i + 1) * bs) * 1000:.1f} ms/prefix",
                  flush=True)
    return np.concatenate(out)


class _CallPrefixes(torch.utils.data.Dataset):
    """In-model encoder runs: one item per call — encoder inputs of all its (or its donor's) utterances and every
    prefix."""

    def __init__(self, ds: PrefixDataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds.calls)

    def __getitem__(self, ci):
        ds = self.ds
        call = ds.calls[ci]
        src = ds.calls[ds.donors[ci]] if ds.audio_mode == "shuffled" else call
        feats, counts = ds.features(src, len(src.texts))
        items = []
        for t in range(1, len(call.texts) + 1):
            ids, text_utt = encode_text(ds.tok, call.texts[:t], max_len=ds.max_text_len,
                                        block_causal=ds.block_causal_text)
            utt, pos = ds.frame_labels(counts, min(t, len(src.texts)))
            items.append({"input_ids": ids, "text_utt": text_utt, "y": call.y, "call": ci, "t": t,
                          "audio_utt": utt, "audio_pos": pos})
        return feats, items


@torch.no_grad()
def predict_online(model, ds, tok, bs, workers, dev):
    """In-model encoder: each utterance is encoded once per call (encoder frames of an utterance do not depend on
    the others, so this equals encoding utterance by utterance as it arrives), then all prefixes reuse the frames."""
    loader = DataLoader(_CallPrefixes(ds), batch_size=None, shuffle=False, num_workers=workers,
                        collate_fn=lambda item: item, **({"prefetch_factor": 4} if workers else {}))
    out, t0, done = [], time.time(), 0
    for ci, (feats, items) in enumerate(loader):
        m = concat_feats(feats)
        with torch.autocast("cuda", torch.bfloat16):
            enc = model.encode_audio(m["feats"].to(dev), m["feat_lens"].to(dev))
        for s in range(0, len(items), bs):
            b = collate_prefix(items[s:s + bs], tok.pad_token_id)
            n = (b["audio_utt"] > 0).sum(1)
            idx = torch.where(torch.arange(b["audio_utt"].shape[1])[None] < n[:, None],
                              torch.arange(b["audio_utt"].shape[1])[None], -1)
            x = {k: v.to(dev, non_blocking=True) for k, v in b.items() if k not in ("y", "call", "t")}
            with torch.autocast("cuda", torch.bfloat16):
                out.append(torch.sigmoid(model(**x, audio_idx=idx.to(dev), enc_feats=enc).float()).cpu().numpy())
        done += len(items)
        if (ci + 1) % 300 == 0:
            print(f"  {ci + 1}/{len(ds.calls)} calls, {(time.time() - t0) / done * 1000:.1f} ms/prefix", flush=True)
    return np.concatenate(out)


def eval_sets(dev_ids):
    """Ledger evaluation targets: (label_files, n_utt, gold) in template order."""
    V = EvalSet(*load_targets("data/test/label"))
    D = EvalSet(*load_targets("data/train/label", set(read_ids(dev_ids))))
    return D, V


def official_41(V: EvalSet, pred_rows: np.ndarray, csv_path=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = csv_path or os.path.join(tmp, "p.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["label_file", "step", "symptom"])
            for c, lf in enumerate(V.label_files):
                for t in range(V.n_utt[c]):
                    w.writerow([lf, t + 1, ";".join(s for s, on in zip(SYMPTOMS, pred_rows[V.offsets[c] + t]) if on)])
        out = os.path.join(tmp, "s.json")
        subprocess.run([sys.executable, "score.py", "--mission", "4-1", "--pred", path, "--label_dir",
                        "data/test/label", "--audio_dir", "data/test/wav", "--out_json", out], check=True,
                       capture_output=True)
        r = json.load(open(out))
    return {"score": r["score"], "calls": len(r["per_sample"]), "warnings": len(r["warnings"])}


def compliant_metrics(S: EvalSet, p: np.ndarray, W=None) -> tuple[dict, dict]:
    """Fixed threshold only: no argmax fallback, top-k or class-dependent threshold."""
    prediction = p >= 0.5
    h = halt_conf(S, p, tau=0.5, t_min=5)
    stopped = prediction[S.offsets[:-1] + h - 1]
    early = earliness(h, S.n_utt)
    mf1 = macro_f1(S.gold, stopped)
    per_call = {"41_p05": per_call_41(S, prediction),
                "42_conf05": (stopped, early, h)}
    result = {"41_p05": float(per_call["41_p05"].mean()),
              "42_conf05": {"score": mf1 * float(early.mean()), "macro_f1": mf1,
                            "earliness": float(early.mean()), "mean_halt": float(h.mean())},
              "empty_prediction_fraction": float((~prediction.any(1)).mean())}
    if W is not None:
        calibrated = apply_platt(p, S.t, W) >= 0.5
        per_call["41_platt05"] = per_call_41(S, calibrated)
        result["41_platt05"] = float(per_call["41_platt05"].mean())
    return result, per_call


def official_42(V: EvalSet, pred_rows: np.ndarray, halts: np.ndarray, csv_path=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = csv_path or os.path.join(tmp, "p.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label_file", "halt_step", "symptom"])
            for lf, h, row in zip(V.label_files, halts, pred_rows):
                writer.writerow([lf, int(h), ";".join(s for s, on in zip(SYMPTOMS, row) if on)])
        out = os.path.join(tmp, "s.json")
        subprocess.run([sys.executable, "score.py", "--mission", "4-2", "--pred", path, "--label_dir",
                        "data/test/label", "--audio_dir", "data/test/wav", "--out_json", out], check=True,
                       capture_output=True)
        result = json.load(open(out))
    return {"score": result["score"], "calls": len(result["per_sample"]), "warnings": len(result["warnings"])}


def score(D, V, p_dev, p_val, run_dir=None):
    W = fit_platt(p_dev, D.t, D.gold_rows)
    result, metrics = compliant_metrics(V, p_val, W)
    result["dev"], _ = compliant_metrics(D, p_dev, W)
    result["dev_platt_is_in_sample"] = True
    paths = {name: os.path.join(run_dir, name + ".csv") if run_dir else None
             for name in ("41_p05", "41_platt05", "42_conf05")}
    result["official"] = {
        "41_p05": official_41(V, p_val >= 0.5, paths["41_p05"]),
        "41_platt05": official_41(V, apply_platt(p_val, V.t, W) >= 0.5, paths["41_platt05"]),
        "42_conf05": official_42(V, metrics["42_conf05"][0], metrics["42_conf05"][2], paths["42_conf05"])}
    for key, checked in result["official"].items():
        expected = result[key]["score"] if key == "42_conf05" else result[key]
        if checked["warnings"] or abs(checked["score"] - expected) > 1e-9:
            raise RuntimeError(f"official fixed-0.5 score mismatch: {key}: {checked} vs {expected}")
    result["legacy_noncompliant"] = {
        "reason": "fallback/top-k decoding and 0.8 stopping violate organizer fixed-0.5 rules",
        "val": summarize(V, standard(V, p_val, W)),
        "dev": summarize(D, standard(D, p_dev, W))}
    return result


def main():
    args = parse_args()
    run_dir = os.path.join("output", args.run_name)
    D, V = eval_sets(args.dev_ids)
    probs = {}
    # New modes always export the requested checkpoint, never cached probabilities from an earlier selection.
    ck = torch.load(os.path.join(run_dir, args.ckpt), map_location="cpu", weights_only=False)
    new_mode = ck["args"].get("max_text_len", 512) != 512 or ck["args"].get("mention_hazard", False)
    todo = [s for s in SPLITS if args.overwrite or new_mode or
            not os.path.exists(os.path.join(run_dir, f"{s}.npz"))]
    if todo:
        a = ck["args"]
        dev = torch.device("cuda")
        tok = AutoTokenizer.from_pretrained(a["backbone"])
        feature = audio_feature(a)
        model = build_model(a, None)
        model.load_checkpoint_state({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
        model.to(dev).eval()
        print(f"[ckpt] {args.ckpt} step {ck['step']} branch_norms {ck.get('branch_norms', {})}", flush=True)
        for s in todo:
            data_dir, cache_split = SPLITS[s]
            S = D if s == "dev" else V
            calls = load_calls(data_dir, [f[:-5] for f in S.label_files], a["cache"], cache_split)
            assert [c.stem + ".json" for c in calls] == S.label_files
            donors = shuffle_donors(calls, seed=a["seed"]) if a["audio_mode"] == "shuffled" else None
            wav_dir = f"{data_dir}/wav" if feature else None
            if a.get("audio_only"):
                # whole-call readouts: the block-causal model gives every prefix exactly its prefix-only output
                ds = AudioCallDataset(calls, [(ci, len(c.texts)) for ci, c in enumerate(calls)], tok, a["cache"],
                                      cache_split, a["audio_mode"], donors, wav_dir=wav_dir, feature=feature,
                                      aut_input=a.get("aut_input", "wideband"))
                print(f"[predict] {s}: {len(calls)} calls (audio only)", flush=True)
                p = predict_accum_calls(model, ds, tok, args, feature, dev)
            elif new_mode and a.get("head_type") == "accum" and a.get("block_causal"):
                ds = AccumCallDataset(calls, [(ci, len(c.texts)) for ci, c in enumerate(calls)], tok, a["cache"],
                                      cache_split, a["audio_mode"], donors, wav_dir=wav_dir, feature=feature or "aut",
                                      block_causal_text=True, aut_input=a.get("aut_input", "wideband"),
                                      max_text_len=a.get("max_text_len", 512))
                print(f"[predict] {s}: {len(calls)} calls (causal accum)", flush=True)
                p = predict_accum_calls(model, ds, tok, args, feature, dev,
                                        return_hazard=a.get("mention_hazard", False))
            else:
                ds = PrefixDataset(calls, all_prefixes(calls), tok, a["cache"], cache_split, a["audio_mode"], donors,
                                   wav_dir=wav_dir, feature=feature or "aut",
                                   block_causal_text=a.get("block_causal", False),
                                   aut_input=a.get("aut_input", "wideband"),
                                   max_text_len=a.get("max_text_len", 512))
                print(f"[predict] {s}: {len(calls)} calls, {len(ds)} prefixes", flush=True)
                p = (predict_online if feature else predict)(model, ds, tok, args.bs, args.num_workers, dev)
            if a.get("mention_hazard"):
                from m4_hazard import hazard_features

                aux = hazard_features(p, [c.texts for c in calls])
                aux_name = "aux_dev.npz" if s == "dev" else "aux_valid.npz"
                np.savez_compressed(os.path.join(run_dir, aux_name), aux=aux,
                                    label_files=np.asarray(S.label_files), n_utt=S.n_utt)
                p = p[:, :9]
            metadata = {"model": "audio only (AuT + frame Transformer)" if a.get("audio_only") else
                        "RoBERTa + audio cross-attention", "head_type": a.get("head_type", "cls"),
                        "aut_input": a.get("aut_input", "wideband"),
                        "block_causal": a.get("block_causal", False), "audio_mode": a["audio_mode"],
                        "run": args.run_name, "ckpt": args.ckpt, "split": s}
            if new_mode:
                metadata.update(max_text_len=a.get("max_text_len", 512),
                                mention_hazard=a.get("mention_hazard", False))
            save_probs(os.path.join(run_dir, f"{s}.npz"), S.label_files, S.n_utt, p, metadata)
            # Uncalibrated p>=0.5, one organizer Mission 4-1 scalar per call, for paired/subgroup comparisons.
            np.savez_compressed(os.path.join(run_dir, f"per_call_{s}_41.npz"),
                                scores=per_call_41(S, p.astype(np.float16) >= 0.5),
                                label_files=np.asarray(S.label_files), n_utt=S.n_utt)
    for s in SPLITS:
        probs[s] = load_probs(os.path.join(run_dir, f"{s}.npz"))["probs"].astype(np.float64)

    if ck["args"].get("max_text_len", 512) != 512:
        # The PE experiment is Mission 4-1 only; do not fit or score a stopping rule.
        p_dev, p_val = (probs[s] >= .5 for s in ("dev", "val"))
        official = official_41(V, p_val, os.path.join(run_dir, "41_p05.csv"))
        val_score = float(per_call_41(V, p_val).mean())
        if official["warnings"] or abs(official["score"] - val_score) > 1e-9:
            raise RuntimeError(f"official 4-1 score mismatch: {official} vs {val_score}")
        report = {"alone": {"41_p05": val_score, "dev": {"41_p05": float(per_call_41(D, p_dev).mean())},
                            "official": {"41_p05": official}}}
    else:
        report = {"alone": score(D, V, probs["dev"], probs["val"], run_dir)}
    with open(os.path.join(run_dir, "eval_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
