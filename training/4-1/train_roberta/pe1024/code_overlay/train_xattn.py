"""Mission 4: RoBERTa (team M3 sam3ep_s0) prefix training with utterance-aligned audio cross-attention.

Recipe follows team rk_early (team rk_early record): continue from M3 sam3ep_s0 for 1 epoch, two
prefixes per fit call (one t ~ U{1..N}, one from the first half), target = call symptoms, positive-weighted BCE
(M3 weights), AdamW lr 1e-5 + linear warmup 6%, SAM rho 0.05, bf16 autocast, effective batch 16.
Only change for X1: the audio branch (new modules at lr --new_lr).

    CUDA_VISIBLE_DEVICES=0 python train_xattn.py --run_name rx_x1 --audio_mode aligned
    CUDA_VISIBLE_DEVICES=1 python train_xattn.py --run_name rx_x0 --audio_mode none

Continuation experiments use --adapt_init output/<4-1-member>/final.pt and the same audio architecture flags.
--max_text_len 1024 --select_dev keeps the original Mission 4-1 objective, tiling learned text PE only.
--mention_hazard --max_text_len 512 --epochs 2 uses the final epoch and adds the shared remain/hazard loss.
Both accept --fit <ids> --max_steps <updates> for genuine GPU smokes; --resume restores optimizer/RNG state.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset_frame.prefix_dataset import (AccumCallDataset, AudioCallDataset, PrefixDataset, accum_call_samples,
                                          all_prefixes, collate_accum_calls, collate_audio_calls, collate_prefix,
                                          load_calls, read_ids, shuffle_donors, train_samples)
from models.audio_only import AudioOnlyAccumClassifier
from models.roberta_xattn import RobertaAudioXAttnClassifier
from models.roberta_xattn.model import XATTN_AFTER
# team M3 RoBERTa (backbone config/tokenizer + sam3ep_s0.pt); DCC_TEAM_SAM points to a copy on another machine
TEAM = os.environ.get("DCC_TEAM_SAM", "pretrained/team_sam")
POS_WEIGHT = [1.38, 1.94, 3.55, 1.00, 2.03, 1.13, 3.35, 3.00, 2.45]  # M3 team_sam, SYMPTOM_CLASSES order


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--audio_mode", required=True, choices=["none", "aligned", "shuffled"])
    p.add_argument("--scope", default="utterance", choices=["utterance", "full"],
                   help="cross-attention range: own utterance only (T_a->V_a) or all audio of utterances 1..t")
    p.add_argument("--backbone", default=f"{TEAM}/backbone")
    p.add_argument("--init", default=f"{TEAM}/sam3ep_s0.pt")
    p.add_argument("--public_backbone",
                   help="public pretrained encoder path/repo; overrides --backbone and disables --init")
    p.add_argument("--cache", default="data/audio_cache_aut")
    p.add_argument("--aut_layers", nargs="+", default=None,
                   help="run the AuT inside the model on log-mels; AuT depth per cross-attention block, "
                        "encoder layer numbers or 'out' (e.g. 16 24 out). Default: cached final AuT output")
    p.add_argument("--aut_lora", type=int, default=0, help="LoRA rank on the in-model AuT (0 = frozen)")
    p.add_argument("--aut_shared_final", action="store_true",
                   help="online final AuT output with the original single shared rx_x1full adapter")
    p.add_argument("--aut_input", default="wideband", choices=["wideband", "narrowband"],
                   help="AuT log-mels: 16 kHz Whisper (0–8 kHz) or 0–4 kHz of the 8 kHz telephone signal with a "
                        "trainable AuT front end (dataset_frame.audio_cache.feature_extractor)")
    p.add_argument("--audio_only", action="store_true",
                   help="no text: online AuT (LoRA --aut_lora) + block-causal frame Transformer + accum head "
                        "(models/audio_only); requires --head_type accum")
    p.add_argument("--adapt_init", help="classifier checkpoint exported by train_adapt.py")
    p.add_argument("--w2v_layers", nargs="+", type=int, default=None,
                   help="run w2v-BERT 2.0 inside the model on fbanks; w2v-BERT layer per cross-attention block")
    p.add_argument("--w2v_train_from", type=int, default=0,
                   help="first trainable w2v-BERT layer (13 = the masked-prediction/BERT module; 0 = frozen)")
    p.add_argument("--xattn_after", nargs="+", type=int, default=list(XATTN_AFTER),
                   help="RoBERTa layers (1-based) followed by a cross-attention block")
    p.add_argument("--xattn_checkpoint", action="store_true", help="recompute cross-attention blocks in backward")
    p.add_argument("--head_type", default="cls", choices=["cls", "accum"])
    p.add_argument("--block_causal", action="store_true", help="causal utterance-block text self-attention")
    p.add_argument("--accum_dim", type=int, default=512)
    p.add_argument("--max_text_len", type=int, default=512, help="text token cap including CLS; grows learned PE")
    p.add_argument("--mention_hazard", action="store_true",
                   help="accum-only 37-logit remain/hazard auxiliary objective (Mission 4-2)")
    p.add_argument("--head_lr_mult", type=float, default=10.0,
                   help="accum-head LR multiplier; accum fusion/encoder modules use --lr")
    p.add_argument("--loss", default="bce", choices=["bce", "bce_jacc"])
    p.add_argument("--bce_w", type=float, default=None, help="BCE mixture weight (default 1 for bce, 0.3 for bce_jacc)")
    p.add_argument("--jacc_w", type=float, default=1.0, help="soft-Jaccard mixture weight")
    p.add_argument("--audio_aux_w", type=float, default=0.0,
                   help="Gradient-Blending-style audio-only auxiliary head on the cross-attention memory and the "
                        "weight of its symptom loss (0 = off); prediction uses the fused head only")
    p.add_argument("--audio_private", action="store_true",
                   help="MISA-style audio-specific late-fusion head on the raw AuT frames (logits added)")
    p.add_argument("--private_diff_w", type=float, default=0.3,
                   help="MISA difference-loss weight between text and private-audio latents")
    p.add_argument("--ogm_alpha", type=float, default=0.0,
                   help="OGM-GE gradient modulation strength between the text and private-audio paths (0 = off)")
    p.add_argument("--mag", action="store_true",
                   help="MAG shift of the token states after --mag_after from own-utterance log-mel statistics")
    p.add_argument("--mag_after", type=int, default=1)
    p.add_argument("--mag_beta", type=float, default=0.5)
    p.add_argument("--pos_weight_power", type=float, default=None,
                   help="fit-prevalence pos_weight=((1-pi)/pi)^power; default keeps legacy fixed weights")
    p.add_argument("--select_dev", action="store_true",
                   help="select each epoch using pooled macro-F1 over all dev prefixes at fixed p>=0.5")
    p.add_argument("--dev_ids", default="configs/dataset/team_dev.txt")
    p.add_argument("--fit", default="configs/dataset/team_fit.txt")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--new_lr", type=float, default=1e-4, help="adapter / cross-attention blocks")
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--sam", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--log_every", type=int, default=200, help="optimizer steps")
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop after this many optimizer steps")
    p.add_argument("--ckpt_dir", default="data/ckpt", help="resume state per run, overwritten after every epoch (SSD)")
    p.add_argument("--resume", action="store_true", help="continue from the resume state in --ckpt_dir")
    p.add_argument("--save_every", type=int, default=0,
                   help="also save the resume state every N optimizer steps (0 = only at epoch ends)")
    args = p.parse_args()
    if args.public_backbone:
        args.backbone, args.init = args.public_backbone, None
    if args.max_text_len < 1:
        p.error("--max_text_len must include CLS and be positive")
    if args.mention_hazard:
        if args.head_type != "accum" or args.audio_only or not args.block_causal:
            p.error("--mention_hazard requires text --head_type accum --block_causal")
        if args.select_dev:
            p.error("--mention_hazard uses the last epoch; do not pass --select_dev")
        if args.max_text_len != 512:
            p.error("--mention_hazard is the independent 512-token experiment; do not combine with PE extension")
        args.loss = "bce_jacc"
        args.bce_w, args.jacc_w = 0.3, 1.0
        if args.pos_weight_power is None:
            args.pos_weight_power = 0.5
    return args


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()
            if k not in ("y", "call", "t", "hazard_targets")}


def build_model(a: dict, init_ckpt):
    """Model from train_xattn.py arguments (also used by evaluate_xattn.py with a run's saved args)."""
    if a.get("audio_only"):
        return AudioOnlyAccumClassifier(aut_lora=a.get("aut_lora", 0), accum_dim=a.get("accum_dim", 512),
                                        aut_input=a.get("aut_input", "wideband"))
    aut_layers = [l if l == "out" else int(l) for l in a["aut_layers"]] if a.get("aut_layers") else None
    return RobertaAudioXAttnClassifier(a["backbone"], init_ckpt, use_audio=a["audio_mode"] != "none",
                                       xattn_after=a.get("xattn_after", XATTN_AFTER),
                                       scope=a.get("scope", "utterance"), aut_layers=aut_layers,
                                       aut_lora=a.get("aut_lora", 0), w2v_layers=a.get("w2v_layers"),
                                       xattn_checkpoint=a.get("xattn_checkpoint", False),
                                       aut_shared_final=a.get("aut_shared_final", False),
                                       head_type=a.get("head_type", "cls"),
                                       block_causal=a.get("block_causal", False),
                                       accum_dim=a.get("accum_dim", 512), aut_input=a.get("aut_input", "wideband"),
                                       audio_aux=a.get("audio_aux_w", 0) > 0, audio_private=a.get("audio_private", False),
                                       mag=a.get("mag", False), mag_after=a.get("mag_after", 1),
                                       mag_beta=a.get("mag_beta", 0.5),
                                       pretrained_backbone=bool(a.get("public_backbone")) and
                                       not a.get("adapt_init"), max_text_len=a.get("max_text_len", 512),
                                       mention_hazard=a.get("mention_hazard", False))


def training_loss(model, x, y, pos_weight, args, prefix_mask, hazard_targets=None):
    """Symptom objective of the prediction plus the losses of the extra audio paths -> (loss, aux outputs)."""
    if getattr(model, "has_aux", False):
        logits, aux = model(**x, return_aux=True)
    else:
        logits, aux = model(**x), {}
    loss = objective(logits, y, pos_weight, args.loss, args.bce_w, args.jacc_w, prefix_mask)
    if getattr(args, "mention_hazard", False):
        from m4_hazard import auxiliary_loss

        loss = loss + auxiliary_loss(aux["hazard_logits"].float(), hazard_targets, mask=prefix_mask)
    if "audio_logits" in aux:
        loss = loss + args.audio_aux_w * objective(aux["audio_logits"], y, pos_weight, args.loss, args.bce_w,
                                                   args.jacc_w, prefix_mask)
    if "z_audio" in aux and args.private_diff_w > 0:
        from models.roberta_xattn.fusion import difference_loss

        loss = loss + args.private_diff_w * difference_loss(aux["z_text"][prefix_mask].float(),
                                                            aux["z_audio"][prefix_mask].float())
    return loss, aux


def positive_score(logits, y, prefix_mask):
    """Mean probability given to the present symptoms over the valid prefixes — the multi-label analogue of OGM's
    true-class probability (absent classes are easy for both paths and would pull every ratio to 1)."""
    p = torch.sigmoid(logits.float())
    y = y.float()[:, None, :].expand_as(p)
    m = prefix_mask[..., None].to(p.dtype) * y
    return (p * m).sum() / m.sum().clamp_min(1)


@torch.no_grad()
def ogm_ge(model, alpha, text_score, audio_score):
    """OGM-GE (Peng et al., CVPR 2022): scale the gradients of the dominant path by 1 - tanh(alpha * (ratio - 1))
    and add Gaussian noise with each gradient tensor's own std to both paths (generalisation enhancement)."""
    ratio = float(text_score / audio_score.clamp_min(1e-6))
    k_text = 1 - math.tanh(alpha * max(ratio - 1, 0.0))
    k_audio = 1 - math.tanh(alpha * max(1 / max(ratio, 1e-6) - 1, 0.0))
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if n.startswith(("enc.", "head.")):
            k = k_text
        elif n.startswith(("private_proj.", "private_head.")) or (n.startswith("aut.") and "lora_" in n):
            k = k_audio
        else:
            continue
        noise = torch.randn_like(p.grad) * p.grad.std() if p.grad.numel() > 1 else torch.zeros_like(p.grad)
        p.grad.mul_(k).add_(noise)
    return {"ogm_ratio": ratio, "ogm_k_text": k_text, "ogm_k_audio": k_audio}


def audio_feature(a: dict):
    """In-model encoder input feature of a run, or None for cached / no audio."""
    if a.get("aut_layers") or a.get("aut_shared_final") or a.get("audio_only"):
        return "aut"
    return "w2vbert" if a.get("w2v_layers") else None


def fit_pos_weight(calls, power, dev):
    if power is None:
        return torch.tensor(POS_WEIGHT, dtype=torch.float32, device=dev)
    labels = np.stack([c.y for c in calls]).astype(np.float64)
    prevalence = labels.mean(axis=0)
    prevalence = np.clip(prevalence, 1e-6, 1 - 1e-6)
    weights = ((1 - prevalence) / prevalence) ** power
    return torch.tensor(weights, dtype=torch.float32, device=dev)


def objective(logits, targets, pos_weight, loss_name, bce_w, jacc_w, prefix_mask=None):
    targets = targets.float()
    if logits.ndim == 3:
        targets = targets[:, None, :].expand_as(logits)
    bce_rows = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    bce_per_prefix = bce_rows.mean(dim=-1)
    if logits.ndim == 2:
        bce = bce_per_prefix.mean()
        if loss_name == "bce":
            return bce
        probs = torch.sigmoid(logits.float())
        intersection = (probs * targets).sum(dim=-1)
        union = (probs + targets - probs * targets).sum(dim=-1)
        jacc = 1 - (intersection + 1e-7) / (union + 1e-7)
        return bce_w * bce + jacc_w * jacc.mean()
    if prefix_mask is None:
        raise ValueError("full-call logits require prefix_mask for loss reduction")
    mask = prefix_mask.to(dtype=bce_per_prefix.dtype)
    n = mask.sum(dim=1).clamp_min(1)
    bce_per_call = (bce_per_prefix * mask).sum(dim=1) / n
    if loss_name == "bce":
        return bce_per_call.mean()
    probs = torch.sigmoid(logits.float())
    intersection = (probs * targets).sum(dim=-1)
    union = (probs + targets - probs * targets).sum(dim=-1)
    jacc = 1 - (intersection + 1e-7) / (union + 1e-7)
    jacc_per_call = (jacc * mask).sum(dim=1) / n
    return bce_w * bce_per_call.mean() + jacc_w * jacc_per_call.mean()


@torch.no_grad()
def predict_accum_calls(model, ds, tok, args, feature, dev, return_hazard=False):
    loader_args = {"batch_size": 1 if feature else args.bs, "shuffle": False,
                   "num_workers": args.num_workers,
                   "collate_fn": lambda batch: (collate_audio_calls if isinstance(ds, AudioCallDataset)
                                                else collate_accum_calls)(batch, tok.pad_token_id)}
    if args.num_workers > 0:
        loader_args["prefetch_factor"] = 4
    probabilities = []
    for batch in DataLoader(ds, **loader_args):
        prefix_mask = batch.pop("prefix_mask").to(dev)
        x = to_dev(batch, dev)
        with torch.autocast("cuda", torch.bfloat16):
            if return_hazard:
                logits, aux = model(**x, return_aux=True)
                logits = torch.cat((logits, aux["hazard_logits"]), dim=-1)
            else:
                logits = model(**x)
            p = torch.sigmoid(logits.float()).cpu().numpy()
        for i in range(len(p)):
            n = int(prefix_mask[i].sum())
            probabilities.append(p[i, :n])
    return np.concatenate(probabilities, axis=0)


@torch.no_grad()
def dev_selection(model, ds, tok, args, feature, dev):
    from evaluate_xattn import predict, predict_online
    from tools.ledger.m4_metrics import EvalSet, per_call_41

    model.eval()
    if args.head_type == "accum":
        probabilities = predict_accum_calls(model, ds, tok, args, feature, dev)
    else:
        probabilities = (predict_online if feature else predict)(model, ds, tok, args.bs, args.num_workers, dev)
    predictions = probabilities >= 0.5
    metric_set = EvalSet([c.stem for c in ds.calls], [len(c.texts) for c in ds.calls],
                         np.stack([c.y for c in ds.calls]).astype(bool))
    call_scores = per_call_41(metric_set, predictions)
    return {"score": float(call_scores.mean()),
            "empty_prediction_fraction": float((~predictions.any(axis=1)).mean()),
            "prefixes": len(probabilities)}


def resume_config(args):
    ignored = {"resume", "num_workers", "log_every", "save_every", "ckpt_dir"}
    return {k: v for k, v in vars(args).items() if k not in ignored}


def main():
    args = parse_args()
    if args.epochs < 1 or args.bs < 1 or args.accum < 1 or args.num_workers < 0:
        raise ValueError("epochs, bs, accum must be positive and num_workers must be nonnegative")
    if args.log_every < 1 or args.save_every < 0 or args.head_lr_mult <= 0:
        raise ValueError("log_every must be positive; save_every must be nonnegative; head_lr_mult must be positive")
    args.bce_w = (0.3 if args.loss == "bce_jacc" else 1.0) if args.bce_w is None else args.bce_w
    if args.bce_w < 0 or args.jacc_w < 0:
        raise ValueError("loss mixture weights must be nonnegative")
    if args.audio_only and (args.head_type != "accum" or args.audio_mode == "none"):
        raise ValueError("--audio_only needs --head_type accum and an audio_mode with audio")

    out = os.path.join("output", args.run_name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.backbone)
    calls = load_calls("data/train", sorted(read_ids(args.fit)), args.cache, "train")
    if not calls:
        raise ValueError(f"fit set {args.fit} contains no usable calls")
    donors = shuffle_donors(calls, seed=args.seed) if args.audio_mode == "shuffled" else None
    dev_calls, dev_ds = None, None
    dev_donors = None
    if args.select_dev:
        fit_ids = {c.stem for c in calls}
        dev_calls = load_calls("data/train", sorted(read_ids(args.dev_ids)), args.cache, "train")
        overlap = fit_ids & {c.stem for c in dev_calls}
        if overlap:
            raise ValueError(f"fit/dev overlap ({len(overlap)} calls), e.g. {sorted(overlap)[:3]}")
        if not dev_calls:
            raise ValueError(f"dev set {args.dev_ids} contains no usable calls")
        dev_donors = shuffle_donors(dev_calls, seed=args.seed) if args.audio_mode == "shuffled" else None
    print(f"[data] fit calls {len(calls)}, audio {args.audio_mode}, head {args.head_type}", flush=True)

    model = build_model(vars(args), args.init).to(dev)
    if args.adapt_init:
        ck = torch.load(args.adapt_init, map_location="cpu", weights_only=False)
        source_type = (ck.get("args") or {}).get("head_type", "cls")
        skip_source_head = args.head_type == "accum" and source_type == "cls"
        if source_type != args.head_type and not skip_source_head:
            raise ValueError(f"cannot initialize {args.head_type} from {source_type} checkpoint {args.adapt_init}")
        model.load_checkpoint_state(ck["state"], load_head=not skip_source_head,
                                    **({"allow_missing_hazard": True} if args.mention_hazard else {}))
        print(f"[adapt_init] {args.adapt_init}, source head {source_type}, "
              f"step {ck.get('step', 'unknown')}, transferred head {not skip_source_head}", flush=True)
    feature = audio_feature(vars(args))
    new = model.new_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.head_type == "accum":
        fresh = model.fresh_modules() if hasattr(model, "fresh_modules") else [model.head]
        head_ids = {id(p) for m in fresh for p in m.parameters() if p.requires_grad}
        head = [p for p in trainable if id(p) in head_ids]
        base = [p for p in trainable if id(p) not in head_ids]
        groups = [{"params": base, "lr": args.lr, "weight_decay": args.wd}]
        if head:
            groups.append({"params": head, "lr": args.lr * args.head_lr_mult, "weight_decay": args.wd})
    else:
        new_ids = {id(p) for p in new}
        base = [p for p in trainable if id(p) not in new_ids]
        groups = [{"params": base, "lr": args.lr, "weight_decay": args.wd}]
        if new:
            groups.append({"params": new, "lr": args.new_lr, "weight_decay": args.wd})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    pos_weight = fit_pos_weight(calls, args.pos_weight_power, dev)

    per_epoch_samples = len(calls) if args.head_type == "accum" else 2 * len(calls)
    epoch_updates = math.ceil(per_epoch_samples / (args.bs * args.accum))
    total_steps = epoch_updates * args.epochs
    steps = min(total_steps, args.max_steps) if args.max_steps else total_steps
    if steps < 1:
        raise ValueError("training schedule has no optimizer steps")
    sch = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    print(f"[model] new params {sum(p.numel() for p in new) / 1e6:.1f}M "
          f"(audio-encoder LoRA {sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n) / 1e6:.2f}M), "
          f"steps {steps}, SAM {args.sam}, loss {args.loss}, pos_weight {pos_weight.tolist()}", flush=True)
    run_args = vars(args) | {"steps": steps, "epoch_updates": epoch_updates, "fit_calls": len(calls),
                             "train_samples_per_epoch": per_epoch_samples, "pos_weight": pos_weight.tolist()}
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(run_args, f, indent=1)
    log = open(os.path.join(out, "log.jsonl"), "a")

    if args.select_dev:
        if args.head_type == "accum":
            dev_samples = [(ci, len(c.texts)) for ci, c in enumerate(dev_calls)]
            dev_ds = (AudioCallDataset if args.audio_only else AccumCallDataset)(
                dev_calls, dev_samples, tok, args.cache, "train", args.audio_mode, dev_donors,
                wav_dir="data/train/wav" if feature else None, feature=feature or "aut",
                block_causal_text=args.block_causal, aut_input=args.aut_input, max_text_len=args.max_text_len)
        else:
            dev_ds = PrefixDataset(dev_calls, all_prefixes(dev_calls), tok, args.cache, "train", args.audio_mode,
                                   dev_donors, wav_dir="data/train/wav" if feature else None,
                                   feature=feature or "aut", block_causal_text=args.block_causal,
                                   aut_input=args.aut_input, max_text_len=args.max_text_len)

    params = [p for p in model.parameters() if p.requires_grad]
    step, seen, start_ep, skip = 0, 0, 0, 0
    best_score, best_epoch, best_step = -float("inf"), None, None
    evaluated_step = -1
    best_path = os.path.join(out, "best.pt")
    resume_path = os.path.join(args.ckpt_dir, args.run_name, "last.pt")
    signature = resume_config(args)
    if args.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        changed = [k for k, v in signature.items() if ck.get("config", {}).get(k, v) != v]
        if changed:
            raise ValueError(f"resume arguments differ from checkpoint: {changed}")
        if ck.get("done"):
            if not os.path.exists(os.path.join(out, "final.pt")) and os.path.exists(best_path):
                shutil.copyfile(best_path, os.path.join(out, "final.pt"))
            print(f"[resume] {resume_path} is already complete at step {ck['step']}; not overtraining", flush=True)
            return
        model.load_checkpoint_state(ck["state"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        step, seen, start_ep, skip = ck["step"], ck["seen"], ck["epoch"], ck["epoch_step"]
        best = ck.get("best", {})
        best_score, best_epoch, best_step = best.get("score", best_score), best.get("epoch"), best.get("step")
        evaluated_step = ck.get("evaluated_step", -1)
        print(f"[resume] {resume_path}: epoch {start_ep + 1}, {skip} optimizer steps into it, step {step}", flush=True)
        if "rng" in ck:
            torch.set_rng_state(ck["rng"]["torch"])
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            np.random.set_state(ck["rng"]["numpy"])
            if "python" in ck["rng"]:
                random.setstate(ck["rng"]["python"])
        if args.select_dev and best_epoch is not None and not os.path.exists(best_path):
            raise FileNotFoundError(f"selected dev checkpoint is missing: {best_path}")

    def save_resume(epoch, epoch_step, done=False):
        os.makedirs(os.path.dirname(resume_path), exist_ok=True)
        best = {"score": best_score, "epoch": best_epoch, "step": best_step,
                "state_path": os.path.relpath(best_path, os.path.dirname(resume_path)) if best_epoch is not None else None}
        state = {"state": model.checkpoint_state(), "opt": opt.state_dict(), "sch": sch.state_dict(), "step": step,
                 "seen": seen, "epoch": epoch, "epoch_step": epoch_step, "best": best,
                 "evaluated_step": evaluated_step, "config": signature,
                 "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                         "numpy": np.random.get_state(), "python": random.getstate()}, "done": done}
        torch.save(state, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    def evaluate_and_select(ep):
        nonlocal best_score, best_epoch, best_step, evaluated_step
        metrics = dev_selection(model, dev_ds, tok, args, feature, dev)
        model.train()
        rec = {"dev_selection": metrics["score"], "dev_empty_prediction_fraction":
               metrics["empty_prediction_fraction"], "dev_prefixes": metrics["prefixes"],
               "step": step, "epoch": ep + 1}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if metrics["score"] > best_score:
            best_score, best_epoch, best_step = metrics["score"], ep + 1, step
            save_model(model, args, step, best_path, dev_selection=metrics)
        evaluated_step = step
        return metrics

    step0, seen0, t0, loss_acc, n_acc = step, seen, time.time(), 0.0, 0
    model.train()
    for ep in range(start_ep, args.epochs):
        if step >= steps:
            break
        opt.zero_grad(set_to_none=True)
        if args.audio_only:
            samples = accum_call_samples(calls, seed=args.seed * 1000 + ep)
            dataset_type, collator = AudioCallDataset, collate_audio_calls
        elif args.head_type == "accum":
            samples = accum_call_samples(calls, seed=args.seed * 1000 + ep)
            dataset_type, collator = AccumCallDataset, collate_accum_calls
        else:
            samples = train_samples(calls, seed=args.seed * 1000 + ep)
            dataset_type, collator = PrefixDataset, collate_prefix
        epoch_step = skip if ep == start_ep else 0
        samples = samples[min(epoch_step * args.bs * args.accum, len(samples)):]
        ds = dataset_type(calls, samples, tok, args.cache, "train", args.audio_mode, donors,
                          wav_dir="data/train/wav" if feature else None, feature=feature or "aut",
                          block_causal_text=args.block_causal, aut_input=args.aut_input,
                          max_text_len=args.max_text_len, mention_hazard=args.mention_hazard)
        loader_args = {"batch_size": args.bs, "shuffle": False, "drop_last": False,
                       "num_workers": args.num_workers, "generator": torch.Generator().manual_seed(args.seed * 1000 + ep),
                       "collate_fn": lambda b: collator(b, tok.pad_token_id)}
        if args.num_workers > 0:
            loader_args["prefetch_factor"] = 4
        batches = iter(DataLoader(ds, **loader_args))
        reached_limit, epoch_finished = False, False
        while True:
            group = []
            for _ in range(args.accum):
                try:
                    group.append(next(batches))
                except StopIteration:
                    break
            if not group:
                epoch_finished = True
                break
            group_count = sum(len(b["y"]) for b in group)
            prepared, group_loss = [], 0.0
            text_score = audio_score = torch.zeros((), device=dev)
            for b in group:
                x, y = to_dev(b, dev), b["y"].to(dev)
                prefix_mask = x.pop("prefix_mask", None)
                hazard_targets = b["hazard_targets"].to(dev) if args.mention_hazard else None
                if feature and not model.audio_trainable:
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        x["enc_feats"] = model.encode_audio(x.pop("feats"), x.pop("feat_lens"))
                prepared.append((x, y, prefix_mask, hazard_targets))
                with torch.autocast("cuda", torch.bfloat16):
                    loss, aux = training_loss(model, x, y, pos_weight, args, prefix_mask, hazard_targets)
                    scaled = loss * len(y) / group_count
                scaled.backward()
                group_loss += float(loss.detach()) * len(y) / group_count
                seen += len(y)
                if args.ogm_alpha > 0:
                    weight = len(y) / group_count
                    text_score = text_score + weight * positive_score(aux["text_logits"], y, prefix_mask).detach()
                    audio_score = audio_score + weight * positive_score(aux["private_logits"], y,
                                                                             prefix_mask).detach()
            if args.sam > 0:
                ps = [p for p in params if p.grad is not None]
                gn = torch.norm(torch.stack([p.grad.norm() for p in ps])) + 1e-12
                eps = [args.sam * p.grad / gn for p in ps]
                with torch.no_grad():
                    for p, e in zip(ps, eps):
                        p.add_(e)
                opt.zero_grad(set_to_none=True)
                for x2, y2, mask2, target2 in prepared:
                    with torch.autocast("cuda", torch.bfloat16):
                        l2, _ = training_loss(model, x2, y2, pos_weight, args, mask2, target2)
                        scaled = l2 * len(y2) / group_count
                    scaled.backward()
                with torch.no_grad():
                    for p, e in zip(ps, eps):
                        p.sub_(e)
                del eps, ps
            if args.ogm_alpha > 0:
                ogm_stats = ogm_ge(model, args.ogm_alpha, text_score, audio_score)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            epoch_step += 1
            loss_acc += group_loss
            n_acc += 1
            if args.save_every and step % args.save_every == 0:
                save_resume(ep, epoch_step)
            if step % args.log_every == 0 or step == steps:
                elapsed = time.time() - t0
                rec = {"step": step, "epoch": ep + 1, "samples": seen, "loss": loss_acc / max(n_acc, 1),
                       "lr": sch.get_last_lr()[0], "samples_per_s": (seen - seen0) / max(elapsed, 1e-9),
                       "eta_min": (steps - step) * elapsed / max(step - step0, 1) / 60,
                       "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "branch_norms": model.branch_norms()}
                if args.ogm_alpha > 0:
                    rec.update(ogm_stats)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                loss_acc, n_acc = 0.0, 0
            if step >= steps:
                reached_limit = True
                epoch_finished = epoch_step >= math.ceil(per_epoch_samples / (args.bs * args.accum))
                break
        if args.select_dev:
            evaluate_and_select(ep)
        if epoch_finished and ep + 1 < args.epochs:
            save_model(model, args, step, os.path.join(out, f"ep{ep + 1}.pt"))
            print(json.dumps({"epoch_done": ep + 1, "step": step}), flush=True)
        if epoch_finished:
            save_resume(ep + 1, 0)
        else:
            save_resume(ep, epoch_step)
        if reached_limit:
            break

    if args.select_dev and evaluated_step != step:
        if start_ep < args.epochs:
            ep = min(max(start_ep, 0), args.epochs - 1)
        else:
            ep = args.epochs - 1
        evaluate_and_select(ep)
        save_resume(args.epochs, 0)
    if args.select_dev:
        if best_epoch is None or not os.path.exists(best_path):
            raise RuntimeError("dev selection did not produce a selected checkpoint")
        shutil.copyfile(best_path, os.path.join(out, "final.pt"))
    else:
        save_model(model, args, step, os.path.join(out, "final.pt"))
    save_resume(args.epochs, 0, done=True)
    log.close()
    print(json.dumps({"done": True, "step": step, "best_dev_selection": best_score if args.select_dev else None,
                      "minutes": (time.time() - t0) / 60}), flush=True)


def save_model(model, args, step, path, dev_selection=None):
    """fp16 trainable/pretrained-text weights (frozen audio-encoder weights are reloaded from their checkpoints)."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.checkpoint_state().items()}
    checkpoint = {"state": state, "args": vars(args), "step": step, "branch_norms": model.branch_norms()}
    if dev_selection is not None:
        checkpoint["dev_selection"] = dev_selection
    torch.save(checkpoint, path)


if __name__ == "__main__":
    main()

