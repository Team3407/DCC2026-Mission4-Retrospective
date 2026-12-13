"""Team Qwen stream recipe (m4_llm_stream.py) for four models:
  --arch qwen              Qwen3-8B-Base text decoder
  --arch qwen (with audio) + the audio cross-attention injection of rx_align_accum_jacc (models/qwen_xattn)
  --arch omni              Qwen3-Omni-30B-A3B thinker reading each utterance's own audio tokens before its text
                           (models/qwen3_omni_cls/stream.py)
  --arch qwen35            the Omni run with the model swapped for a Qwen3.5-family text decoder, text only
                           (default Qwen3.8-27B, models/qwen35_cls/stream.py; needs transformers >= 5)

Recipe kept from the text model: NF4 + LoRA r16 (lr 1e-4), head Linear(hidden, 9) (lr 1e-3), AdamW wd 0, warmup 3 %
+ linear decay over len(fit) * epochs // accum updates, one call per forward, accum 8, grad clip 1.0,
0.3 * BCE(pos_weight = ((1 - pi) / pi) ** 0.5 from fit prevalence) + soft Jaccard, averaged over the call's moments,
1024 text tokens, python-random call order per epoch, no autocast on the text path. As in the recipe, the update
condition uses the in-epoch call index, so the leftover microbatches of an epoch are applied with the next epoch's
first update. Audio modules (AuT LoRA, adapter, frame position, cross-attention) join the LoRA group (lr 1e-4).

Each epoch saves its trainable weights and dev probabilities; the epoch with the best dev strict p>=0.5 4-1 is
selected, and only then Validation is predicted and scored (evaluate_xattn.score: fixed 0.5 rules, official
score.py check).

    CUDA_VISIBLE_DEVICES=0 python train_qwen_cls.py --run_name qx_s1 --seed 1 --adapt_init output/qx_s1_align/classifier.pt
    CUDA_VISIBLE_DEVICES=0 python train_qwen_cls.py --run_name qomni_jacc --arch omni --seed 0
    CUDA_VISIBLE_DEVICES=0 python train_qwen_cls.py --run_name q38_text --arch qwen35 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset_frame.prefix_dataset import read_ids
from dataset_frame.qwen_stream_dataset import (OmniCallDataset, QwenCallDataset, TextCallDataset, build_items,
                                               collate_omni, prefix_item)
from evaluate_xattn import eval_sets, score
from tools.ledger.m4_format import load_probs, save_probs
from tools.ledger.m4_metrics import EvalSet, per_call_41


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_name", required=True)
    p.add_argument("--arch", default="qwen", choices=["qwen", "omni", "qwen35"])
    p.add_argument("--model", default=None,
                   help="default: Qwen3-8B-Base (qwen) / Qwen3-Omni-30B-A3B-Instruct (omni) / Qwen3.8-27B (qwen35)")
    p.add_argument("--revision", default=None)
    p.add_argument("--no_audio", action="store_true", help="qwen only: text-only model with the same code")
    p.add_argument("--adapt_init", help="qwen only: classifier.pt exported by train_adapt.py --arch qwen (head excluded)")
    p.add_argument("--fit", default="configs/dataset/team_fit.txt")
    p.add_argument("--dev_ids", default="configs/dataset/team_dev.txt")
    p.add_argument("--maxlen", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=12288,
                   help="omni/qwen35: padded tokens per forward; the calls of one update are packed into forwards")
    p.add_argument("--aut_lora", type=int, default=16)
    p.add_argument("--pos_weight", type=float, default=0.5)
    p.add_argument("--bce_w", type=float, default=0.3)
    p.add_argument("--jacc_w", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--check_stream", type=int, default=5)
    p.add_argument("--save_every", type=int, default=400, help="optimizer steps between resume states")
    p.add_argument("--log_every", type=int, default=400, help="calls")
    p.add_argument("--limit_calls", type=int, default=0, help="smoke only")
    p.add_argument("--limit_dev", type=int, default=0, help="smoke only; skips Validation and scoring")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ckpt_dir", default="data/ckpt")
    return p.parse_args()


def to_dev(b):
    return {k: [x.cuda(non_blocking=True) for x in v] if isinstance(v, list) else v.cuda(non_blocking=True)
            for k, v in b.items() if k != "y"}


def packed(calls, budget: int):
    """Consecutive calls grouped so that (calls in group) x (longest input) <= budget; budget 0 = one call each."""
    group, longest = [], 0
    for c in calls:
        n = len(c["input_ids"]) if c["input_ids"].dim() == 1 else c["input_ids"].shape[1]
        if group and (budget <= 0 or max(longest, n) * (len(group) + 1) > budget):
            yield group
            group, longest = [], 0
        group.append(c)
        longest = max(longest, n)
    if group:
        yield group


def main():
    a = parse_args()
    if a.arch != "qwen" and (a.no_audio or a.adapt_init):
        raise ValueError("--no_audio/--adapt_init apply to --arch qwen only")
    if a.arch == "omni":
        from models.qwen3_omni_cls.stream import OMNI_REPO as default_model, OMNI_REVISION as default_revision
    elif a.arch == "qwen35":
        from models.qwen35_cls.stream import QWEN35_REPO as default_model, QWEN35_REVISION as default_revision
    else:
        from models.qwen_xattn.model import QWEN_REPO as default_model, QWEN_REVISION as default_revision
    if a.model is None:
        a.model, a.revision = default_model, a.revision or default_revision
    has_audio = a.arch == "omni" or (a.arch == "qwen" and not a.no_audio)
    packs = a.arch in ("omni", "qwen35")  # calls of one update packed into right-padded forwards
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = os.path.join("output", a.run_name)
    work = os.path.join(a.ckpt_dir, a.run_name)
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    fit_ids = set(read_ids(a.fit))
    dev_ids = set(read_ids(a.dev_ids))
    if fit_ids & dev_ids:
        raise ValueError("fit/dev leakage")
    _, _, _, fit = build_items(tok, "data/train/label", fit_ids, a.maxlen)
    dev_files, dev_n, dev_gold, dev = build_items(tok, "data/train/label", dev_ids, a.maxlen)
    if a.limit_calls:
        fit = fit[:a.limit_calls]
    if a.limit_dev:
        dev_files, dev_n, dev_gold, dev = dev_files[:a.limit_dev], dev_n[:a.limit_dev], dev_gold[:a.limit_dev], dev[:a.limit_dev]
    wav = "data/train/wav" if has_audio else None

    def dataset(items, wav_dir):
        if a.arch == "omni":
            return OmniCallDataset(items, wav_dir, tok)
        return TextCallDataset(items) if a.arch == "qwen35" else QwenCallDataset(items, wav_dir)

    if a.arch == "omni":
        from models.qwen3_omni_cls.stream import OmniStreamClassifier
        model = OmniStreamClassifier(a.model, a.revision, lora_r=a.r)
    elif a.arch == "qwen35":
        from models.qwen35_cls.stream import Qwen35TextStreamClassifier
        model = Qwen35TextStreamClassifier(a.model, a.revision, lora_r=a.r)
    else:
        from models.qwen_xattn.model import QwenAudioXAttnClassifier
        model = QwenAudioXAttnClassifier(a.model, a.revision, use_audio=has_audio, lora_r=a.r, aut_lora=a.aut_lora)
    if a.adapt_init:
        ck = torch.load(a.adapt_init, map_location="cpu", weights_only=False)
        model.load_checkpoint_state({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()},
                                    load_head=False)
        print(f"[adapt_init] {a.adapt_init} step {ck.get('step')}", flush=True)
        del ck
    groups = model.trainable_groups()
    trainable = groups["text"] + groups["audio"] + groups["head"]
    pi = np.stack([it["y"] for it in fit]).mean(0)
    pw = torch.tensor(((1 - pi) / pi) ** a.pos_weight, dtype=torch.float32, device="cuda")
    opt = torch.optim.AdamW([{"params": groups["text"] + groups["audio"], "lr": a.lr},
                             {"params": groups["head"], "lr": a.head_lr}], weight_decay=0.0)
    steps = len(fit) * a.epochs // a.accum
    sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
    config = vars(a) | {"steps": steps, "fit_calls": len(fit), "dev_calls": len(dev), "pos_weight_values": pw.tolist(),
                        "trainable_m": {k: sum(p.numel() for p in v) / 1e6 for k, v in groups.items()},
                        "xattn_after": list(model.xattn_after)}
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(config, f, indent=1)
    log = open(os.path.join(out, "log.jsonl"), "a", buffering=1)

    def record(v):
        print(json.dumps(v, ensure_ascii=False), flush=True)
        log.write(json.dumps(v, ensure_ascii=False) + "\n")

    def logits(group):
        """Per-call logits [T_i, 9] of a group of dataset items in one forward (omni/qwen35) or one call (qwen)."""
        if packs:
            return model(**to_dev(collate_omni(group)))
        assert len(group) == 1
        return [model(**to_dev(group[0]))]

    budget = a.max_tokens if packs else 0

    def loader(items, indices):
        kw = {"prefetch_factor": 4} if a.num_workers else {}
        return DataLoader(Subset(dataset(items, wav), indices), batch_size=None, shuffle=False,
                          num_workers=a.num_workers, **kw)

    @torch.no_grad()
    def predict(items, wav_dir):
        model.eval()
        kw = {"prefetch_factor": 4} if a.num_workers else {}
        calls = DataLoader(dataset(items, wav_dir), batch_size=None, num_workers=a.num_workers, **kw)
        outp = [torch.sigmoid(lg).cpu().numpy() for g in packed(calls, budget) for lg in logits(g)]
        model.train()
        return np.concatenate(outp)

    def check_stream(items, k):
        """Readouts of the first half of a call alone equal those of the whole call (no future leakage)."""
        worst = 0.0
        ds = dataset(items[:k], wav)
        with torch.no_grad():
            model.eval()
            for i, it in enumerate(items[:k]):
                full = torch.sigmoid(logits([ds[i]])[0])
                t = len(it["ends"]) // 2 + 1
                part = torch.sigmoid(logits([dataset([prefix_item(it, t)], wav)[0]])[0])
                worst = max(worst, (part - full[:t]).abs().max().item())
            model.train()
        return worst

    resume_path = os.path.join(work, "last.pt")
    step, start_ep, start_k, order = 0, 1, 0, None
    epoch_dev = {}
    if a.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_checkpoint_state(ck["state"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        step, start_ep, start_k, order, epoch_dev = ck["step"], ck["epoch"], ck["k"], ck["order"], ck["epoch_dev"]
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        del ck
        record({"resume": True, "step": step, "epoch": start_ep, "k": start_k})

    def save_resume(ep, k, order_):
        torch.save({"state": model.checkpoint_state(), "opt": opt.state_dict(), "sch": sch.state_dict(), "step": step,
                    "epoch": ep, "k": k, "order": order_, "epoch_dev": epoch_dev,
                    "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}},
                   resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    record({"fit": len(fit), "dev": len(dev), "steps": steps, "audio": has_audio,
            "trainable_m": config["trainable_m"], "pos_weight": config["pos_weight_values"]})
    dev_set = EvalSet(dev_files, dev_n, dev_gold)
    model.train()
    t0, run, seen = time.time(), 0.0, 0
    for ep in range(start_ep, a.epochs + 1):
        if ep in epoch_dev:
            continue
        if order is None or ep != start_ep:
            order = list(range(len(fit)))
            random.shuffle(order)
            start_k = 0
        buffer = []
        for k, b in enumerate(loader(fit, order[start_k:]), start=start_k):
            buffer.append(b)
            if (k + 1) % a.accum and k + 1 != len(fit):
                continue
            for group in packed(buffer, budget):
                losses = []
                for lg, c in zip(logits(group), group):
                    y = c["y"].cuda()[None].expand_as(lg)
                    loss = a.bce_w * torch.nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)
                    if a.jacc_w > 0:
                        p = torch.sigmoid(lg)
                        loss = loss + a.jacc_w * (1 - (p * y).sum(-1) / (p + y - p * y).sum(-1).clamp_min(1e-6)).mean()
                    losses.append(loss)
                total = torch.stack(losses).sum()
                if not torch.isfinite(total):
                    raise FloatingPointError(f"nonfinite loss at epoch {ep} call {k}")
                (total / a.accum).backward()
                run += total.item()
                seen += len(group)
            buffer = []
            if (k + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sch.step()
                opt.zero_grad()
                step += 1
                if step % a.save_every == 0:
                    save_resume(ep, k + 1, order)
            if (k + 1) % a.log_every == 0:
                el = time.time() - t0
                record({"epoch": ep, "k": k + 1, "step": step, "loss": run / a.log_every, "lr": sch.get_last_lr(),
                        "minutes": el / 60, "epoch_eta_h": el / seen * (len(fit) - k - 1) / 3600,
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "branch_norms": model.branch_norms()})
                run = 0.0
        if ep == 1 and a.check_stream:
            record({"check_stream_calls": a.check_stream, "max_prob_diff": check_stream(dev, a.check_stream)})
        P = predict(dev, wav)
        desc = {"omni": f"{a.model} thinker NF4 + LoRA r{a.r} (attention), utterance audio tokens + text",
                "qwen35": f"{a.model} NF4 + LoRA r{a.r} (attention / linear-attention projections), text only",
                "qwen": f"{a.model} NF4 + LoRA r{a.r}" + (" + AuT LoRA CA18/24/30" if has_audio else "")}[a.arch]
        save_probs(os.path.join(work, f"dev_ep{ep}.npz"), dev_files, dev_n, P, {"model": desc, "epoch": ep, "seed": a.seed})
        score_ep = float(per_call_41(dev_set, P >= 0.5).mean())
        torch.save({"state": model.checkpoint_state(), "args": config, "epoch": ep, "step": step, "dev": score_ep},
                   os.path.join(work, f"ep{ep}.pt"))
        epoch_dev[ep] = score_ep
        record({"epoch_done": ep, "step": step, "dev_strict_41": score_ep,
                "dev_empty_fraction": float((~(P >= 0.5).any(1)).mean()), "minutes": (time.time() - t0) / 60})
        save_resume(ep + 1, 0, None)
        order = None

    best_ep = max(epoch_dev, key=epoch_dev.get)
    record({"selected_epoch": best_ep, "dev_by_epoch": epoch_dev})
    if a.limit_dev:
        record({"done": True, "smoke": True})
        return
    ck = torch.load(os.path.join(work, f"ep{best_ep}.pt"), map_location="cpu", weights_only=False)
    model.load_checkpoint_state(ck["state"])
    torch.save(ck | {"selected_by": "dev strict p>=0.5 per-call 4-1"}, os.path.join(out, "final.pt"))
    del ck
    D, V = eval_sets(a.dev_ids)
    assert list(D.label_files) == list(dev_files)
    dev_probs = load_probs(os.path.join(work, f"dev_ep{best_ep}.npz"))["probs"]
    save_probs(os.path.join(out, "dev.npz"), dev_files, dev_n, dev_probs,
               {"model": config["model"], "run": a.run_name, "epoch": best_ep, "split": "dev"})
    val_files, val_n, _, val = build_items(tok, "data/test/label", None, a.maxlen)
    assert list(V.label_files) == list(val_files)
    val_probs = predict(val, "data/test/wav" if has_audio else None)
    save_probs(os.path.join(out, "val.npz"), val_files, val_n, val_probs,
               {"model": config["model"], "run": a.run_name, "epoch": best_ep, "split": "val"})
    report = {"alone": score(D, V, dev_probs.astype(np.float64), val_probs.astype(np.float64), out),
              "selected_epoch": best_ep, "dev_by_epoch": epoch_dev}
    with open(os.path.join(out, "eval_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    record({"done": True, "selected_epoch": best_ep, "val_41_p05": report["alone"]["41_p05"],
            "val_42_conf05": report["alone"]["42_conf05"]["score"], "minutes": (time.time() - t0) / 60})
    log.close()


if __name__ == "__main__":
    main()
