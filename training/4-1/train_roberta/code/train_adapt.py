"""Utterance-masked audio/text adaptation before rx_x1full classification.

Only team_fit is optimized. A deterministic team_dev subset selects the checkpoint;
the selected model is also measured on the full eligible dev set. No symptom loss,
Validation access, ensembles, or cached student AuT features are used here.

--arch qwen applies the same pretraining to the Qwen3-8B-Base streaming classifier (models/qwen_xattn); its text
LoRA, AuT LoRA and audio modules form the three optimizer groups (--lr, --audio_lr, --new_lr).
"""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset_frame.adaptation_dataset import (AdaptationDataset, adaptation_samples,
                                               collate_adaptation, estimate_mask_mean)
from dataset_frame.prefix_dataset import load_calls, read_ids
from models.roberta_xattn.adaptation import AudioTextAdaptation
from train_xattn import TEAM, build_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_name', required=True)
    p.add_argument('--arch', default='roberta', choices=['roberta', 'qwen'])
    p.add_argument('--qwen_model', default='Qwen/Qwen3-8B-Base')
    p.add_argument('--qwen_revision', default='49e3418fbbbca6ecbdf9608b4d22e5a407081db4')
    p.add_argument('--backbone', default=f'{TEAM}/backbone')
    p.add_argument('--init', default=f'{TEAM}/sam3ep_s0.pt')
    p.add_argument('--public_backbone',
                   help='public pretrained RoBERTa path/repo; overrides --backbone and disables --init')
    p.add_argument('--fit', default='configs/dataset/team_fit.txt')
    p.add_argument('--dev_ids', default='configs/dataset/team_dev.txt')
    p.add_argument('--cache', default='data/audio_cache_aut', help='utterance metadata only, not student features')
    p.add_argument('--aut_lora', type=int, default=16)
    p.add_argument('--aut_input', default='wideband', choices=['wideband', 'narrowband'],
                   help='student AuT log-mels (narrowband also trains the AuT front end); the teacher target is '
                        'always the original AuT on wideband log-mels')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--bs', type=int, default=4)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--audio_lr', type=float, default=1e-5)
    p.add_argument('--new_lr', type=float, default=1e-4)
    p.add_argument('--wd', type=float, default=.01)
    p.add_argument('--warmup', type=float, default=.06)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=6)
    p.add_argument('--save_every', type=int, default=500)
    p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--log_every', type=int, default=50)
    p.add_argument('--dev_limit', type=int, default=256, help='fixed dev calls for intermediate checkpoint selection')
    p.add_argument('--limit_calls', type=int, default=0, help='smoke only; 0 uses all fit calls')
    p.add_argument('--max_steps', type=int, default=0, help='smoke only')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--contrastive_weight', type=float, default=0.0,
                   help='weight for symmetric multi-positive audio/text InfoNCE; 0 disables its heads')
    p.add_argument('--contrastive_temperature', type=float, default=.07)
    p.add_argument('--init_adaptation', help='transfer an older full adaptation checkpoint; only new contrastive projection keys may be absent')
    p.add_argument('--epoch_offset', type=int, default=0,
                   help='absolute training epoch offset for new sample/mask draws; dev corruption stays fixed at epoch 0')
    p.add_argument('--ckpt_dir', default='data/ckpt')
    args = p.parse_args()
    if args.public_backbone:
        if args.arch != 'roberta' or args.init_adaptation:
            raise ValueError('--public_backbone starts fresh RoBERTa adaptation, without an adaptation checkpoint')
        args.backbone, args.init = args.public_backbone, None
    return args


def move(batch, device):
    return {k: move(v, device) if isinstance(v, dict) else v.to(device, non_blocking=True)
            for k, v in batch.items()}


def rng_state():
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
            'numpy': np.random.get_state(), 'python': random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def atomic_save(value, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(value, path + '.tmp')
    os.replace(path + '.tmp', path)


def loader(ds, args, *, drop_last=False):
    kw = {'prefetch_factor': 2} if args.num_workers else {}
    return DataLoader(ds, batch_size=args.bs, shuffle=False, drop_last=drop_last,
                      num_workers=args.num_workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(args.seed),
                      collate_fn=partial(collate_adaptation, pad_id=ds.tokenizer.pad_token_id), **kw)


@torch.no_grad()
def validate(model, ds, args, device):
    model.eval()
    total = {
        'text_loss': 0., 'audio_loss': 0., 'contrastive_loss_sum': 0.,
        'contrastive_weighted_loss_sum': 0., 'text_correct': 0, 'text_count': 0,
        'audio_count': 0, 'text_examples': 0, 'audio_examples': 0, 'examples': 0,
        'contrastive_anchor_count': 0, 'contrastive_retrieval_correct': 0,
        'contrastive_retrieval_count': 0, 'contrastive_group_count': 0,
        'contrastive_duplicate_group_count': 0,
    }
    for batch in loader(ds, args):
        batch = move(batch, device)
        with torch.autocast('cuda', torch.bfloat16):
            result = model(batch)
        nt = int((batch['modes'] != 1).sum())
        na = int((batch['modes'] != 0).sum())
        total['text_loss'] += float(result['text_loss']) * nt
        total['audio_loss'] += float(result['audio_loss']) * na
        anchors = int(result['contrastive_anchor_count'])
        total['contrastive_loss_sum'] += float(result['contrastive_loss']) * anchors
        total['contrastive_weighted_loss_sum'] += float(result['contrastive_weighted_loss']) * anchors
        for key in ('text_correct', 'text_count', 'audio_count'):
            total[key] += int(result[key])
        for key in ('contrastive_anchor_count', 'contrastive_retrieval_correct',
                    'contrastive_retrieval_count', 'contrastive_group_count',
                    'contrastive_duplicate_group_count'):
            total[key] += int(result[key])
        total['text_examples'] += nt
        total['audio_examples'] += na
        total['examples'] += len(batch['modes'])
    total['text_loss'] /= max(1, total['text_examples'])
    total['audio_loss'] /= max(1, total['audio_examples'])
    total['contrastive_loss'] = total.pop('contrastive_loss_sum') / max(1, total['contrastive_anchor_count'])
    total['contrastive_weighted_loss'] = (
        total.pop('contrastive_weighted_loss_sum') / max(1, total['contrastive_anchor_count'])
    )
    total['loss'] = total['text_loss'] + total['audio_loss'] + total['contrastive_weighted_loss']
    total['text_accuracy'] = total['text_correct'] / max(1, total['text_count'])
    total['contrastive_retrieval_accuracy'] = (
        total['contrastive_retrieval_correct'] / max(1, total['contrastive_retrieval_count'])
    )
    model.train()
    return total


def main():
    args = parse_args()
    if args.epoch_offset < 0:
        raise ValueError('epoch_offset must be nonnegative')
    if args.arch == 'qwen' and args.aut_input != 'wideband':
        raise ValueError('--aut_input narrowband is implemented for --arch roberta only')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    out = os.path.join('output', args.run_name)
    work = os.path.join(args.ckpt_dir, args.run_name)
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    resume_path = os.path.join(work, 'last.pt')
    best_path = os.path.join(work, 'best.pt')
    if args.arch == 'qwen':
        tok = AutoTokenizer.from_pretrained(args.qwen_model, revision=args.qwen_revision)
        tok.mask_token = '<|fim_pad|>'  # Qwen has no mask token; an existing, otherwise unused special token
    else:
        tok = AutoTokenizer.from_pretrained(args.backbone)
    fit_ids, dev_ids = sorted(read_ids(args.fit)), sorted(read_ids(args.dev_ids))
    if set(fit_ids) & set(dev_ids):
        raise ValueError('fit/dev leakage')
    if args.limit_calls:
        fit_ids = fit_ids[:args.limit_calls]
    calls = load_calls('data/train', fit_ids, args.cache, 'train')
    dev_calls = load_calls('data/train', dev_ids, args.cache, 'train')
    mean_path = os.path.join(out, 'mask_mean.npy')
    if os.path.exists(mean_path):
        mean = np.load(mean_path)
    else:
        mean = estimate_mask_mean(calls, tok, 'data/train/wav', max_utterances=128, aut_input=args.aut_input)
        np.save(mean_path, mean)
    samples0 = adaptation_samples(calls, seed=args.seed * 1000)
    if not samples0:
        raise ValueError('no eligible adaptation examples')
    steps_per_epoch = math.ceil(math.ceil(len(samples0) / args.bs) / args.accum)
    steps = steps_per_epoch * args.epochs
    if args.max_steps:
        steps = min(steps, args.max_steps)
    config = vars(args) | {'audio_mode': 'aligned', 'scope': 'full', 'aut_shared_final': True,
                           'aut_layers': None, 'xattn_checkpoint': True,
                           'xattn_after': [18, 24, 30] if args.arch == 'qwen' else [12, 16, 20],
                           'steps': steps, 'fit_calls': len(calls),
                           'eligible_fit_calls': len({ci for ci, _ in samples0}),
                           'samples_per_epoch': len(samples0)}
    with open(os.path.join(out, 'args.json'), 'w') as f:
        json.dump(config, f, indent=1)
    if args.arch == 'qwen':
        from models.qwen_xattn.adaptation import QwenAudioTextAdaptation
        from models.qwen_xattn.model import QwenAudioXAttnClassifier
        classifier = QwenAudioXAttnClassifier(args.qwen_model, args.qwen_revision, aut_lora=args.aut_lora,
                                              xattn_after=config['xattn_after'])
        adaptation_type = QwenAudioTextAdaptation
    else:
        classifier = build_model(config, args.init)
        adaptation_type = AudioTextAdaptation
    model = adaptation_type(
        classifier, contrastive_weight=args.contrastive_weight,
        contrastive_temperature=args.contrastive_temperature,
    ).to(device)
    if args.init_adaptation and not (args.resume and os.path.exists(resume_path)):
        init_ck = torch.load(args.init_adaptation, map_location='cpu', weights_only=False)
        model.load_checkpoint_state(init_ck['state'], allow_missing_contrastive=True)
        del init_ck
    text, audio, new = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if args.arch == 'qwen':
            group = text if name.startswith('classifier.net.') else audio if 'lora_' in name else new
        else:
            group = audio if 'lora_' in name else text if name.startswith('classifier.enc.') else new
        group.append(p)
    params = text + audio + new
    opt = torch.optim.AdamW([{'params': text, 'lr': args.lr},
                             {'params': audio, 'lr': args.audio_lr},
                             {'params': new, 'lr': args.new_lr}], weight_decay=args.wd)
    schedule = get_linear_schedule_with_warmup(opt, int(steps * args.warmup), steps)
    fixed = [dev_calls[i] for i in np.random.default_rng(0).permutation(len(dev_calls))[:args.dev_limit]]
    def dataset(cs, samples, ep=0, offset=0):
        return AdaptationDataset(cs, samples, tok, 'data/train/wav', seed=args.seed, epoch=ep,
                                 mask_mean=mean, sample_offset=offset, text_prefix=' ' if args.arch == 'qwen' else '',
                                 aut_input=args.aut_input)
    dev_ds = dataset(fixed, adaptation_samples(fixed, seed=90210))
    step, start_ep, skip, best = 0, args.epoch_offset, 0, float('inf')
    if args.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location='cpu', weights_only=False)
        model.load_checkpoint_state(ck['state'])
        opt.load_state_dict(ck['opt'])
        schedule.load_state_dict(ck['schedule'])
        step, start_ep, skip, best = ck['step'], ck['epoch'], ck['batch'], ck['best']
        restore_rng(ck['rng'])
        del ck
        print(json.dumps({'resume_step': step, 'epoch': start_ep, 'batch': skip}), flush=True)
    def save_resume(ep, batch):
        atomic_save({'state': model.checkpoint_state(), 'opt': opt.state_dict(),
                     'schedule': schedule.state_dict(), 'step': step, 'epoch': ep, 'batch': batch,
                     'best': best, 'rng': rng_state(), 'args': config}, resume_path)
    log = open(os.path.join(out, 'log.jsonl'), 'a', buffering=1)
    def record(value):
        print(json.dumps(value), flush=True)
        log.write(json.dumps(value) + '\n')
    record({'fit_calls': len(calls), 'samples': len(samples0), 'steps': steps,
            'trainable_m': sum(p.numel() for p in params) / 1e6,
            'lora_m': sum(p.numel() for p in audio) / 1e6,
            'fixed_dev_examples': len(dev_ds)})
    t0, step0 = time.time(), step
    loss_keys = ('loss', 'text_loss', 'audio_loss', 'contrastive_loss', 'contrastive_weighted_loss')
    contrastive_count_keys = (
        'contrastive_anchor_count', 'contrastive_retrieval_correct', 'contrastive_retrieval_count',
        'contrastive_group_count', 'contrastive_duplicate_group_count',
    )
    sums, contrastive_counts, batches = {key: 0. for key in loss_keys}, {
        key: 0 for key in contrastive_count_keys
    }, 0
    model.train()
    for ep in (range(start_ep, args.epoch_offset + args.epochs) if step < steps else ()):
        samples = adaptation_samples(calls, seed=args.seed * 1000 + ep)
        offset = skip if ep == start_ep else 0
        ds = dataset(calls, samples[offset * args.bs:], ep, offset=offset * args.bs)
        n_batches = math.ceil(len(ds) / args.bs)
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader(ds, args)):
            group_start = (i // args.accum) * args.accum
            group_size = min(args.accum, n_batches - group_start)
            batch = move(batch, device)
            with torch.autocast('cuda', torch.bfloat16):
                result = model(batch)
                loss = result['loss'] / group_size
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite pretraining loss at step {step}')
            loss.backward()
            for key in loss_keys:
                sums[key] += float(result[key].detach())
            for key in contrastive_count_keys:
                contrastive_counts[key] += int(result[key])
            batches += 1
            if (i + 1) % args.accum and i + 1 != n_batches:
                continue
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == steps:
                elapsed = time.time() - t0
                record({
                    'step': step, 'epoch': ep + 1,
                    **{key: value / batches for key, value in sums.items()},
                    **contrastive_counts,
                    'grad_norm': float(grad), 'lr': schedule.get_last_lr(),
                    'minutes': elapsed / 60,
                    'eta_min': (steps - step) * elapsed / max(1, step - step0) / 60,
                    'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
                })
                sums = {key: 0. for key in loss_keys}
                contrastive_counts = {key: 0 for key in contrastive_count_keys}
                batches = 0
            if step % args.eval_every == 0 or step == steps:
                state = rng_state()
                metrics = validate(model, dev_ds, args, device)
                restore_rng(state)
                record({'step': step, 'dev_fixed': metrics})
                if metrics['loss'] < best:
                    best = metrics['loss']
                    atomic_save({'state': model.checkpoint_state(), 'step': step, 'args': config,
                                 'dev_fixed': metrics}, best_path)
            if step % args.save_every == 0 or step == steps:
                save_resume(ep, offset + i + 1)
            if step >= steps:
                break
        if step >= steps:
            break
        save_resume(ep + 1, 0)
    # Export the dev-selected classifier, not a reconstruction decoder or teacher.
    ck = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_checkpoint_state(ck['state'])
    chosen_step = ck['step']
    full_ds = dataset(dev_calls, adaptation_samples(dev_calls, seed=90210))
    full_dev = validate(model, full_ds, args, device)
    record({'selected_step': chosen_step, 'dev_full': full_dev})
    atomic_save({'state': {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                           for k, v in model.classifier.checkpoint_state().items()},
                 'args': config, 'step': chosen_step, 'dev_fixed': ck['dev_fixed'],
                 'dev_full': full_dev, 'branch_norms': model.classifier.branch_norms()},
                os.path.join(out, 'classifier.pt'))
    # Keep one final resumable state on SSD; no automatic removal of user checkpoints.
    with open(os.path.join(out, 'pretrain_report.json'), 'w') as f:
        json.dump({'selected_step': chosen_step, 'completed_step': step, 'dev_fixed': ck['dev_fixed'],
                   'dev_full': full_dev, 'minutes': (time.time()-t0)/60}, f, indent=1)
    record({'done': True, 'step': step, 'selected_step': chosen_step, 'minutes': (time.time()-t0)/60})
    log.close()


if __name__ == '__main__':
    main()
