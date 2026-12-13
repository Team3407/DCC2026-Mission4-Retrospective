"""Team first-mention targets, discrete survival loss, and causal stop features."""
import re

import numpy as np
import torch
import torch.nn.functional as F

_PATTERNS = tuple(map(re.compile, (
    r'열이|열나|열 나|열도|고열|미열|체온|뜨거', r'토하|토를|토했|토해|구토|게우|오바이트', r'머리|두통',
    r'배가|배를|배 아|복통|명치|아랫배|윗배', r'어지|어질|빙빙', r'찢|베였|베인|피가|피 나|출혈|상처',
    r'메스|울렁|속이 안 좋|토할 것|미식|구역', r'기운|힘이 없|힘없|못 일어|축 처|처져|기력', r'숨|호흡|헉헉',
)))


def _first_mention(texts):
    return np.asarray([next((j for j, text in enumerate(texts) if pattern.search(text)), len(texts))
                       for pattern in _PATTERNS])


def encode_targets(texts, labels):
    """[T,28]: any future positive mention, then nine bins, events and risk flags."""
    n = len(texts)
    time = np.arange(n)[:, None]
    first = _first_mention(texts)[None]
    risk = (np.asarray(labels)[None] > 0) & (first > time)
    happened = first < n
    observed = happened & risk
    dist = np.where(happened, first - time, n - 1 - time)
    # Censored calls contribute only to bins that are completely observed.
    bins = np.where(observed, (dist > 2).astype(int) + (dist > 5) + (dist > 10),
                    (dist >= 2).astype(int) + (dist >= 5) + (dist >= 10))
    return np.column_stack((observed.any(axis=1), bins * risk, observed, risk)).astype(np.float32)


def auxiliary_loss(aux_logits, target, mask=None):
    """Team recipe: rem BCE and survival NLL, 0.5 each; equal weight per call."""
    z = aux_logits.float()
    target = target.float()
    remain = F.binary_cross_entropy_with_logits(z[..., 0], target[..., 0], reduction='none')
    hazard = z[..., 1:].unflatten(-1, (9, 4))
    bins = target[..., 1:10, None]
    event = target[..., 10:19, None].bool()
    risk = target[..., 19:28].bool()
    index = torch.arange(4, device=z.device)
    log_loss = F.softplus(hazard).masked_fill(~(index < bins), 0)
    log_loss += F.softplus(-hazard).masked_fill(~((index == bins) & event), 0)
    nll = log_loss.sum(-1).masked_fill(~risk, 0).mean(-1)
    per_step = .5 * (remain + nll)
    if mask is None:
        return per_step.mean()
    return (per_step.masked_fill(~mask, 0).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def hazard_features(probabilities, calls_text):
    """Team stop features [rem, p5(9), q(9), product(1-q)]; observed mention mask uses only each prefix."""
    p = np.asarray(probabilities, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 46:
        raise ValueError('expected 46 probability columns')
    unseen = np.concatenate([np.arange(len(texts))[:, None] < _first_mention(texts)[None] for texts in calls_text])
    if len(unseen) != len(p):
        raise ValueError('probability rows and transcript utterances do not align')
    h = p[:, 10:].reshape(-1, 9, 4)
    p5 = 1 - (1 - h[..., 0]) * (1 - h[..., 1])
    q = p[:, :9] * unseen * p5
    return np.column_stack((p[:, 9], p5, q, np.prod(1 - q, axis=1)))
