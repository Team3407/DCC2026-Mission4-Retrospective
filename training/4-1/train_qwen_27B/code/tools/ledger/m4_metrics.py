"""팀 표준 지표 (공식 score.py와 같은 식의 numpy 구현) 와 paired bootstrap.

4-1  순간 Jaccard |G∩P|/|G∪P| 를 통화 안에서 평균, 다시 통화 평균
4-2  중단 시점 예측의 풀링 Macro-F1(정답·예측 모두 없는 클래스 제외) × 평균 조기판단력
     조기판단력 = 0.5 + 0.5·(1 − max(h, 5)/N)
m4_register.py가 Validation에서 이 값과 공식 score.py 값이 같은지 매번 대조한다.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


class EvalSet:
    """한 집합의 평가 대상과 확률 행 배치."""

    def __init__(self, label_files, n_utt, gold):
        self.label_files = list(label_files)
        self.n_utt = np.asarray(n_utt)
        self.gold = np.asarray(gold, dtype=bool)
        self.offsets = np.concatenate([[0], np.cumsum(self.n_utt)])
        self.call = np.repeat(np.arange(len(self.n_utt)), self.n_utt)
        self.t = np.concatenate([np.arange(1, n + 1) for n in self.n_utt])     # 지금까지 받은 발화조각 수
        self.gold_rows = self.gold[self.call]


# ----------------------------------------------------------------------------- 판정 규칙

def dec_top1(p: np.ndarray) -> np.ndarray:
    """p ≥ 0.5인 증상, 하나도 없으면 최고 확률 1개 (빈 예측을 내지 않는다)."""
    on = p >= 0.5
    empty = ~on.any(1)
    on[np.where(empty)[0], p[empty].argmax(1)] = True
    return on


def dec_jacc(p: np.ndarray) -> np.ndarray:
    """기대 Jaccard가 최대인 확률 상위 k개 (k ≥ 1, 클래스 독립 근사·Poisson-binomial)."""
    M, C = p.shape
    order = np.argsort(-p, 1)
    ps = np.take_along_axis(p, order, 1)
    best_val = np.full(M, -1.0); best_k = np.ones(M, dtype=int)
    for k in range(1, C + 1):
        rest = ps[:, k:]
        dist = np.zeros((M, C - k + 1)); dist[:, 0] = 1.0
        for j in range(rest.shape[1]):
            q = rest[:, j:j + 1]
            dist[:, 1:] = dist[:, 1:] * (1 - q) + dist[:, :-1] * q
            dist[:, 0] *= (1 - q[:, 0])
        val = ps[:, :k].sum(1) * (dist / (k + np.arange(C - k + 1))[None]).sum(1)
        better = val > best_val
        best_val[better], best_k[better] = val[better], k
    on = np.zeros((M, C), dtype=bool)
    np.put_along_axis(on, order, np.arange(C)[None] < best_k[:, None], 1)
    return on


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p, t, y, iters=30, l2=1e-3) -> np.ndarray:
    """증상별 보정 p' = σ(a·logit p + b·log(1+t) + c). dev의 모든 시점에서 log-loss 최소화. 반환 [9, 3]."""
    lt = np.log1p(t)
    W = np.zeros((p.shape[1], 3)); W[:, 0] = 1.0
    for c in range(p.shape[1]):
        x = np.stack([logit(p[:, c]), lt, np.ones_like(lt)], 1)
        yy, w = y[:, c].astype(float), W[c].copy()
        for _ in range(iters):
            q = 1 / (1 + np.exp(-x @ w))
            step = np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x + l2 * np.eye(3), x.T @ (q - yy) + l2 * w)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        W[c] = w
    return W


def apply_platt(p, t, W):
    z = W[None, :, 0] * logit(p) + W[None, :, 1] * np.log1p(t)[:, None] + W[None, :, 2]
    return 1 / (1 + np.exp(-z))


def halt_conf(S: EvalSet, p: np.ndarray, tau=0.8, t_min=5) -> np.ndarray:
    """t ≥ t_min이고 최고 확률 ≥ tau인 첫 시점(1-based), 없으면 N."""
    ok = (S.t >= t_min) & (p.max(1) >= tau)
    h = S.n_utt.copy()
    for i in range(len(h)):
        idx = np.flatnonzero(ok[S.offsets[i]:S.offsets[i + 1]])
        if len(idx):
            h[i] = idx[0] + 1
    return h


# ----------------------------------------------------------------------------- 지표

def per_call_41(S: EvalSet, pred_rows: np.ndarray) -> np.ndarray:
    inter = (S.gold_rows & pred_rows).sum(1); union = (S.gold_rows | pred_rows).sum(1)
    j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return np.add.reduceat(j, S.offsets[:-1]) / S.n_utt


def earliness(h, n):
    return 0.5 + 0.5 * np.maximum(0.0, 1.0 - np.maximum(h, 5) / n)


def pooled_42(W: np.ndarray, G: np.ndarray, P: np.ndarray, E: np.ndarray) -> np.ndarray:
    """W [B, C] 통화 가중치(복원추출 횟수) → [B] 4-2 점수. W가 전부 1이면 공식 점수."""
    tp = W @ (G & P).astype(float); fp = W @ (~G & P).astype(float); fn = W @ (G & ~P).astype(float)
    keep = (tp + fp + fn) > 0
    f1 = np.where(keep, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return (f1 * keep).sum(1) / np.maximum(keep.sum(1), 1) * (W @ E) / W.sum(1)


def macro_f1(G, P) -> float:
    return float(pooled_42(np.ones((1, len(G))), G, P, np.ones(len(G)))[0])


def standard(S: EvalSet, p: np.ndarray, W_cal=None) -> dict:
    """표준 지표와 bootstrap용 통화별 값. W_cal(dev에서 적합한 보정)이 있으면 4-1 보정판도 낸다."""
    last = S.offsets[1:] - 1
    out = {"41_top1": per_call_41(S, dec_top1(p)),
           "fullcall_mf1": macro_f1(S.gold, p[last] >= 0.5)}                     # 예선 M3 기준(통화 끝, 0.5)
    if W_cal is not None:
        out["41_jacc_cal"] = per_call_41(S, dec_jacc(apply_platt(p, S.t, W_cal)))
    h = halt_conf(S, p)
    out["42_conf08"] = (dec_top1(p[S.offsets[:-1] + h - 1]), earliness(h, S.n_utt), h)
    return out


def summarize(S: EvalSet, m: dict) -> dict:
    """standard()의 통화별 값을 표에 쓸 숫자로 줄인다."""
    res = {"fullcall_mf1": m["fullcall_mf1"]}
    for k in ("41_top1", "41_jacc_cal"):
        if k in m:
            res[k] = float(m[k].mean())
    P, E, h = m["42_conf08"]
    res["42_conf08"] = {"score": float(pooled_42(np.ones((1, len(E))), S.gold, P, E)[0]),
                        "macro_f1": macro_f1(S.gold, P), "earliness": float(E.mean()), "mean_halt": float(h.mean())}
    return res


# ----------------------------------------------------------------------------- paired bootstrap

def bootstrap(S: EvalSet, a, b, kind: str, n_boot=2000, seed=0) -> dict:
    """같은 통화 재표본을 A(기준)·B(후보)에 적용한 차이 B − A의 분포.
    kind '4-1': a, b = 통화별 점수 [C] / '4-2': a, b = (예측 [C, 9], 조기판단력 [C])."""
    n = len(S.n_utt)
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    if kind == "4-1":
        diff = W @ (b - a) / n
        point = float(b.mean() - a.mean())
    else:
        diff = pooled_42(W, S.gold, b[0], b[1]) - pooled_42(W, S.gold, a[0], a[1])
        one = np.ones((1, n))
        point = float(pooled_42(one, S.gold, b[0], b[1])[0] - pooled_42(one, S.gold, a[0], a[1])[0])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"diff": point, "ci95": [float(lo), float(hi)], "p_le_0": float((diff <= 0).mean()), "n_boot": n_boot}
