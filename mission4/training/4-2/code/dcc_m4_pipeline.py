"""DCC 2026 Mission 4-2 최종 모델 — 전체 학습·재현 단일 파일.

하위 명령 (경로는 모두 config.env: DCC_DATA_ROOT, DCC_MODELS_ROOT, DCC_SPLITS, DCC_AUX — README.md 참고)
  f1   {tapt,full,prefix,export,all}  KLUE RoBERTa-large 접두 적응 [CLS] (팀 M3-2 레시피)
  f2   {train,export,all}             KLUE 블록 인과 + 인과 LAAT (팀 bc-laat-tapt-sam 레시피)
  f3                                  Qwen3-1.7B-Base bf16 + LoRA r16, 지시문 + 줄바꿈 (F3b)
  aux  {train,avg}                    Qwen3-8B-Base NF4 + LoRA 생존분석 보조 출력 20열 (정지 분류기 입력)
  mix  write                          앞단 확률 가중 평균 (채택 .5/.2/.3)
  halt {train,eval}                   정지 분류기 (HGB BAG6 · 정책 반복 3 · MSL300) — 둘 다 최종 모델 저장, eval은 dev OOF도
  all [--no-aux]                      위 전부를 순서대로. 기본은 AUX(생존분석 8B)까지 학습, --no-aux면 DCC_AUX의 기존 출력 사용

모든 학습 단계의 로그 (단계 폴더마다)
  train.log(사람용, KST) · metrics.jsonl(기계용) · config.json · env.json · inputs.json · artifacts.json(산출 sha256)
  + 로그 루트(--log-root, 기본 = 단계 폴더의 부모)에 모든 단계를 한 줄씩 모은 pipeline.log, 실행 목록 runs.jsonl

원본: 팀 실험 코드를 합쳤다 — F1 tapt_train·hx_train·hx_export·data·sam,
      F2 m4_stream·m4_export_ledger,
      F3·AUX m4_llm_stream, 결합 front_mix, 정지 lhalt_par(m4_lhalt 병렬판).
각 모델의 연산·난수 사용 순서는 원본(및 이전 단일 파일 f1_klue_m32.py · f2_laat.py · f3_qwen17_stream.py ·
a_qwen8b_remhaz.py)과 같다. 원본 대비 차이: gradient checkpointing 미사용(수학적으로 동일), systemd 디스패치·재개 없음.
speaker·시각·메타데이터는 어떤 모델의 입력에도 쓰지 않는다. 판정 p ≥ .5, 정지 P ≥ .5(점수 ≥ 0) 고정.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import socket
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
from transformers import (  # noqa: E402
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]   # 팀 공통 증상 순서
KST = ZoneInfo("Asia/Seoul")
# ---- 경로: 전부 config.env(환경변수) 한 곳에서 받는다. 기본값 = 이 파일 옆 splits/, models/ 와 현재 폴더의 data/
HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DCC_DATA_ROOT", "data"))                 # train/label, valid/label (AI-Hub json)
MODELS_ROOT = Path(os.environ.get("DCC_MODELS_ROOT", HERE / "models"))    # download_models.py가 받은 사전학습 모델
SPLITS = Path(os.environ.get("DCC_SPLITS", HERE / "splits"))              # fit.txt 26,284 / dev.txt 2,916 통화
FIT_IDS, DEV_IDS = SPLITS / "fit.txt", SPLITS / "dev.txt"
AUX_PATTERN = os.environ.get("DCC_AUX", "")                               # 정지 분류기 AUX 입력 aux_{dev,valid}.npz 경로('@' = dev/valid)


# =========================================================================== 공통: 로그
class RunLog:
    """단계 폴더: 사람용 train.log + 기계용 metrics.jsonl + config/env/inputs/artifacts.json.
    로그 루트: 모든 단계의 사람용 줄을 모은 pipeline.log, 단계 시작·종료를 모은 runs.jsonl."""

    def __init__(self, run_dir: Path, stage: str, args, env=True):
        self.dir = Path(run_dir)
        if self.dir.exists() and any(self.dir.iterdir()) and not getattr(args, "overwrite", False):
            raise FileExistsError(f"이미 있는 run 폴더: {self.dir} (덮어쓰려면 --overwrite)")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.root = Path(getattr(args, "log_root", None) or self.dir.parent)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stage, self.t0 = stage, time.time()
        self.log = logging.getLogger(f"{stage}:{self.dir}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fmt.converter = lambda *_: datetime.now(KST).timetuple()
        pfmt = logging.Formatter(f"%(asctime)s | {stage:<12} | %(message)s")
        pfmt.converter = fmt.converter
        handlers = [(logging.FileHandler(self.dir / "train.log", encoding="utf-8"), fmt),
                    (logging.StreamHandler(sys.stdout), fmt),
                    (logging.FileHandler(self.root / "pipeline.log", encoding="utf-8"), pfmt)]
        for h, f in handlers:
            h.setFormatter(f)
            self.log.addHandler(h)
        self.jsonl = (self.dir / "metrics.jsonl").open("a", encoding="utf-8")
        self.write_json("config.json", {"stage": stage, **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
        if env:
            self.write_json("env.json", environment())
        self._runs({"event": "start", "stage": stage, "run_dir": str(self.dir)})
        self.info(f"==== {stage} 시작 | run_dir={self.dir}")
        self.info("설정 " + json.dumps({k: str(v) for k, v in vars(args).items()}, ensure_ascii=False))

    def _runs(self, rec):
        with open(self.root / "runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": datetime.now(KST).isoformat(timespec="seconds"), **rec}, ensure_ascii=False, default=str) + "\n")

    def info(self, msg):
        self.log.info(msg)

    def event(self, kind, **kv):
        rec = {"time": datetime.now(KST).isoformat(timespec="seconds"), "elapsed_s": round(time.time() - self.t0, 1), "event": kind, **kv}
        self.jsonl.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        self.jsonl.flush()

    def write_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    def close(self, artifacts: dict | None = None, status="completed"):
        art = {k: {"path": str(p), "sha256": sha256(p) if Path(p).is_file() else None,
                   "bytes": Path(p).stat().st_size if Path(p).is_file() else None} for k, p in (artifacts or {}).items()}
        el = round(time.time() - self.t0, 1)
        self.write_json("artifacts.json", {"status": status, "elapsed_s": el, "files": art})
        self._runs({"event": "end", "stage": self.stage, "run_dir": str(self.dir), "status": status, "elapsed_s": el,
                    "artifacts": {k: v["sha256"] for k, v in art.items()}})
        self.info(f"==== {self.stage} {status} | {fmt_dur(time.time() - self.t0)}")
        self.jsonl.close()
        for h in list(self.log.handlers):
            h.close()
            self.log.removeHandler(h)


def environment():
    import transformers
    env = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, "transformers": transformers.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "cpu_count": os.cpu_count(), "argv": sys.argv, "cwd": os.getcwd(),
           "script_sha256": sha256(__file__),
           "env": {k: os.environ.get(k) for k in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "PYTORCH_CUDA_ALLOC_CONF", "TZ",
                                                  "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
           "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "float32_matmul_precision": torch.get_float32_matmul_precision()}
    for mod in ("peft", "bitsandbytes", "sklearn"):
        with contextlib.suppress(Exception):
            env[mod] = __import__(mod).__version__
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, gpu_total_gib=round(p.total_memory / 2**30, 2))
    return env


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_dur(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def gpu_mem():
    if not torch.cuda.is_available():
        return {}
    return {"mem_alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
            "mem_reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
            "mem_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def model_manifest(model_dir: Path):
    """<모델 폴더의 부모>/_MANIFEST.json(download_models.py 기록)에서 rev를 찾는다(없으면 config 해시)."""
    model_dir = Path(model_dir)
    man = model_dir.parent / "_MANIFEST.json"
    if man.is_file():
        m = json.loads(man.read_text()).get(model_dir.name)
        if m:
            return {"hf_id": m["hf_id"], "revision": m["revision_resolved"]}
    cfg = model_dir / "config.json"
    return {"config_sha256": sha256(cfg) if cfg.is_file() else None}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def need_cuda():
    """GPU 단계: 조용한 CPU 대체 없음. 주 스레드에서 CUDA 컨텍스트 먼저(fGPU + transformers 5 스레드 적재 대비)."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA가 필요합니다(조용한 CPU 대체 없음).")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        print("경고: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 — fp32 행렬곱이 TF32로 강제된다(원 실험과 다름, env.sh로 해제).", flush=True)
    torch.zeros(1, device="cuda")


# =========================================================================== 공통: 팀 공통 확률 형식 (m4_format 규칙)
def ledger_targets(label_dir, ids=None):
    """json 파일명 오름차순, 9증상 정답 없으면 제외, 발화 없으면 제외. ids = 파일 stem 집합. (files, n_utt, gold)"""
    files, n_utt, gold = [], [], []
    for fn in sorted(f for f in os.listdir(label_dir) if f.lower().endswith(".json")):
        if ids is not None and os.path.splitext(fn)[0] not in ids:
            continue
        d = json.loads((Path(label_dir) / fn).read_text(encoding="utf-8"))
        raw = set(d.get("symptom") or [])
        g = [s in raw for s in SYMPTOMS]
        if not any(g) or not (d.get("utterances") or []):
            continue
        files.append(fn)
        n_utt.append(len(d["utterances"]))
        gold.append(g)
    return files, np.array(n_utt, dtype=np.int64), np.array(gold, dtype=bool)


def save_probs(path, files, n_utt, probs, meta):
    probs = np.asarray(probs, dtype=np.float32)
    assert probs.shape == (int(np.sum(n_utt)), 9) and np.isfinite(probs).all()
    np.savez_compressed(path, label_files=np.array(files), n_utt=np.asarray(n_utt, dtype=np.int32),
                        probs=probs.astype(np.float16), meta=json.dumps(meta, ensure_ascii=False))


def per_call_41(n_utt, gold, pred):
    G = np.repeat(gold, n_utt, 0)
    inter, union = (G & pred).sum(1), (G | pred).sum(1)
    j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return np.add.reduceat(j, np.concatenate([[0], np.cumsum(n_utt)])[:-1]) / n_utt




# =========================================================================== 공통: 팀 공용 지표 도구 (m4_format · m4_metrics 내장)
# 결합·정지 단계의 평가 대상 로딩과 지표(공식 score.py와 같은 식). 원본: dcc-m4-ledger/tools (b36ae2e).
def m4f_load_targets(label_dir: str, ids: set[str] | None = None):
    """템플릿 load_samples()와 같은 순서·필터로 평가 대상을 읽는다.

    json 파일명 오름차순, 9개 클래스 필터 후 정답이 비면 제외, 발화가 없으면 제외.
    ids가 있으면 파일 stem이 ids에 있는 통화만 남긴다(splits/dev.txt 등).
    반환: (label_files list[str], n_utt [C] int, gold [C, 9] bool)
    """
    files, n_utt, gold = [], [], []
    for fn in sorted(f for f in os.listdir(label_dir) if f.lower().endswith(".json")):
        if ids is not None and os.path.splitext(fn)[0] not in ids:
            continue
        with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
            d = json.load(f)
        raw = set(d.get("symptom") or [])
        g = [s in raw for s in SYMPTOMS]
        utts = d.get("utterances") or []
        if not any(g) or not utts:
            continue
        files.append(fn); n_utt.append(len(utts)); gold.append(g)
    return files, np.array(n_utt, dtype=np.int64), np.array(gold, dtype=bool)


def m4f_save_probs(path: str, label_files, n_utt, probs, meta: dict) -> None:
    """규격대로 저장한다. 확률은 float16으로 줄인다(팀의 모든 지표는 이 반올림 값으로 계산한다)."""
    probs = np.asarray(probs, dtype=np.float32)
    assert probs.shape == (int(np.sum(n_utt)), len(SYMPTOMS)), f"probs shape {probs.shape}"
    assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1, "확률은 [0, 1]의 유한값이어야 한다"
    np.savez_compressed(path, label_files=np.array(label_files), n_utt=np.asarray(n_utt, dtype=np.int32),
                        probs=probs.astype(np.float16), meta=json.dumps(meta, ensure_ascii=False))


def m4f_load_probs(path: str) -> dict:
    """규격 파일을 읽는다. 원본이 float32여도 float16으로 반올림한 값을 돌려준다(저장본과 같은 값)."""
    z = np.load(path, allow_pickle=False)
    missing = {"label_files", "n_utt", "probs"} - set(z.files)
    assert not missing, f"{path}: 키 없음 {missing}"
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return {"label_files": [str(x) for x in z["label_files"]], "n_utt": z["n_utt"].astype(np.int64),
            "probs": z["probs"].astype(np.float16).astype(np.float32), "meta": meta}


def m4f_check_probs(d: dict, label_files, n_utt, name: str) -> None:
    """확률 파일이 평가 대상과 정확히 같은 통화·같은 길이·같은 순서인지 확인한다."""
    assert d["label_files"] == list(label_files), f"{name}: 통화 목록/순서가 평가 대상과 다르다 " \
        f"({len(d['label_files'])} vs {len(label_files)})"
    assert np.array_equal(d["n_utt"], n_utt), f"{name}: 통화별 발화조각 수가 다르다"
    p = d["probs"]
    assert p.shape == (int(n_utt.sum()), len(SYMPTOMS)), f"{name}: probs shape {p.shape}"
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f"{name}: 확률이 [0, 1] 밖"


m4m_EPS = 1e-6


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


def m4m_dec_top1(p: np.ndarray) -> np.ndarray:
    """p ≥ 0.5인 증상, 하나도 없으면 최고 확률 1개 (빈 예측을 내지 않는다)."""
    on = p >= 0.5
    empty = ~on.any(1)
    on[np.where(empty)[0], p[empty].argmax(1)] = True
    return on


def m4m_logit(p):
    p = np.clip(p, m4m_EPS, 1 - m4m_EPS)
    return np.log(p / (1 - p))


def m4m_fit_platt(p, t, y, iters=30, l2=1e-3) -> np.ndarray:
    """증상별 보정 p' = σ(a·m4m_logit p + b·log(1+t) + c). dev의 모든 시점에서 log-loss 최소화. 반환 [9, 3]."""
    lt = np.log1p(t)
    W = np.zeros((p.shape[1], 3)); W[:, 0] = 1.0
    for c in range(p.shape[1]):
        x = np.stack([m4m_logit(p[:, c]), lt, np.ones_like(lt)], 1)
        yy, w = y[:, c].astype(float), W[c].copy()
        for _ in range(iters):
            q = 1 / (1 + np.exp(-x @ w))
            step = np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x + l2 * np.eye(3), x.T @ (q - yy) + l2 * w)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        W[c] = w
    return W


def m4m_apply_platt(p, t, W):
    z = W[None, :, 0] * m4m_logit(p) + W[None, :, 1] * np.log1p(t)[:, None] + W[None, :, 2]
    return 1 / (1 + np.exp(-z))


def m4m_halt_conf(S: EvalSet, p: np.ndarray, tau=0.8, t_min=5) -> np.ndarray:
    """t ≥ t_min이고 최고 확률 ≥ tau인 첫 시점(1-based), 없으면 N."""
    ok = (S.t >= t_min) & (p.max(1) >= tau)
    h = S.n_utt.copy()
    for i in range(len(h)):
        idx = np.flatnonzero(ok[S.offsets[i]:S.offsets[i + 1]])
        if len(idx):
            h[i] = idx[0] + 1
    return h


def m4m_earliness(h, n):
    return 0.5 + 0.5 * np.maximum(0.0, 1.0 - np.maximum(h, 5) / n)


def m4m_pooled_42(W: np.ndarray, G: np.ndarray, P: np.ndarray, E: np.ndarray) -> np.ndarray:
    """W [B, C] 통화 가중치(복원추출 횟수) → [B] 4-2 점수. W가 전부 1이면 공식 점수."""
    tp = W @ (G & P).astype(float); fp = W @ (~G & P).astype(float); fn = W @ (G & ~P).astype(float)
    keep = (tp + fp + fn) > 0
    f1 = np.where(keep, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return (f1 * keep).sum(1) / np.maximum(keep.sum(1), 1) * (W @ E) / W.sum(1)


def m4m_macro_f1(G, P) -> float:
    return float(m4m_pooled_42(np.ones((1, len(G))), G, P, np.ones(len(G)))[0])


M4_FORMAT = SimpleNamespace(SYMPTOMS=SYMPTOMS, load_targets=m4f_load_targets, save_probs=m4f_save_probs, load_probs=m4f_load_probs, check_probs=m4f_check_probs)
M4_METRICS = SimpleNamespace(EPS=m4m_EPS, EvalSet=EvalSet, dec_top1=m4m_dec_top1, logit=m4m_logit, fit_platt=m4m_fit_platt, apply_platt=m4m_apply_platt, halt_conf=m4m_halt_conf, earliness=m4m_earliness, pooled_42=m4m_pooled_42, macro_f1=m4m_macro_f1)


def ledger_tools():
    """(m4_format, m4_metrics) 내장판."""
    return M4_FORMAT, M4_METRICS


# =========================================================================== F1 KLUE RoBERTa-large M3-2 (f1_klue_m32.py)
def concat_texts(texts) -> str:
    """화자나 발화 구분 토큰 없이 공백으로 전사를 연결한다."""
    return " ".join(str(t).strip() for t in texts if str(t).strip())


@dataclass
class Dialogue:
    label_file: str
    texts: tuple
    labels: list


def read_split_ids(path: Path) -> set:
    names = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    names = [x if x.endswith(".json") else x + ".json" for x in names]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"비어 있거나 중복된 분할 목록: {path}")
    return set(names)


def load_dialogues(label_dir: Path, label_files: set) -> list[Dialogue]:
    """서울 구급 + 9증상 정답이 있는 통화. 발화는 (startAt, endAt) 오름차순. 분할 목록의 통화가 빠지면 오류."""
    out = []
    for path in sorted(Path(label_dir).glob("*.json")):
        if path.name not in label_files:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        parts = str(raw.get("audioPath", "")).replace("\\", "/").split("/")
        if raw.get("disasterLarge") != "구급" or "Seoul" not in parts:   # 데이터 선별에만 사용(모델 입력 아님)
            continue
        gold = set(raw.get("symptom") or [])
        labels = [float(s in gold) for s in SYMPTOMS]
        utts = sorted(raw.get("utterances") or [], key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))
        if not any(labels) or not utts:
            continue
        out.append(Dialogue(path.name, tuple(str(u.get("text", "")) for u in utts), labels))
    missing = set(label_files) - {d.label_file for d in out}
    if missing:
        raise ValueError(f"분할 목록에서 누락·제외된 통화 {len(missing)}개: {sorted(missing)[:3]}")
    return out


class TokDataset(Dataset):
    """오른쪽 절단 토큰화(int32 보관). items[i] = (ids, labels)."""

    def __init__(self, texts, labels, tokenizer, max_length):
        self.items, self.truncated = [], 0
        for text, lab in zip(texts, labels, strict=True):
            ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
            if len(ids) > max_length:
                self.truncated += 1
                ids = tokenizer.encode(text, truncation=True, max_length=max_length)
            self.items.append((np.asarray(ids, dtype=np.int32), lab))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, lab = self.items[i]
        return {"input_ids": ids.tolist(), "labels": lab}

    def n_tokens(self):
        return int(sum(len(x[0]) for x in self.items))


class LengthBatchSampler(Sampler):
    """길이순 인접 샘플을 묶고, 학습 시 완전한 배치들의 순서만 epoch별로 섞는다(불완전 배치는 마지막)."""

    def __init__(self, dataset, batch_size, *, shuffle=False, seed=42):
        self.indices = sorted(range(len(dataset)), key=lambda i: len(dataset.items[i][0]))
        self.batch_size, self.shuffle, self.seed, self.epoch = batch_size, shuffle, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)

    def __iter__(self):
        b = [self.indices[i:i + self.batch_size] for i in range(0, len(self.indices), self.batch_size)]
        if self.shuffle:
            full = len(self.indices) // self.batch_size
            head = b[:full]
            random.Random(self.seed + self.epoch).shuffle(head)
            b = head + b[full:]
        return iter(b)


class PadCollator:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, items):
        batch = self.tok.pad([{"input_ids": it["input_ids"]} for it in items], padding=True,
                             return_attention_mask=True, return_tensors="pt")
        batch["labels"] = torch.tensor([it["labels"] for it in items], dtype=torch.float32)
        return batch


@contextlib.contextmanager
def sam_perturb(parameters, rho):
    """첫 기울기 방향으로 ρ·g/‖g‖ 이동한 지점에서 두 번째 기울기를 계산하고, 끝나면 원래 가중치로 되돌린다."""
    parameters = [p for p in parameters if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in parameters]))
    if not torch.isfinite(norm):
        raise RuntimeError("SAM 첫 gradient norm이 유한하지 않습니다.")
    scale = rho / (norm + 1e-12)
    originals = []
    try:
        with torch.no_grad():
            for p in parameters:
                originals.append((p, p.detach().clone()))
                p.add_(p.grad * scale)
        yield norm
    finally:
        with torch.no_grad():
            for p, o in originals:
                p.copy_(o)


class MlmCollator:
    def __init__(self, tokenizer, probability, seed):
        self.tok = tokenizer
        self.c = DataCollatorForLanguageModeling(tokenizer, mlm_probability=probability, seed=seed)

    def __call__(self, items):
        batch = self.c([{"input_ids": it["input_ids"]} for it in items])
        if not (batch["labels"] != -100).any():   # 예측 토큰 0개 배치의 NaN 방지(원본과 같음)
            special = torch.tensor([self.tok.get_special_tokens_mask(r.tolist(), already_has_special_tokens=True)
                                    for r in batch["input_ids"]], dtype=torch.bool)
            row, col = (~special & batch["attention_mask"].bool()).nonzero()[0].tolist()
            batch["labels"][row, col] = batch["input_ids"][row, col]
            batch["input_ids"][row, col] = self.tok.mask_token_id
        return batch


def mlm_loader(ds, tok, a, epoch=None):
    sampler = LengthBatchSampler(ds, a.batch_size if epoch is not None else a.eval_batch_size,
                                 shuffle=epoch is not None, seed=a.seed)
    sampler.set_epoch(epoch or 0)
    seed = a.seed + epoch if epoch is not None else a.seed + 10_000_000
    return DataLoader(ds, batch_sampler=sampler, collate_fn=MlmCollator(tok, a.mlm_probability, seed),
                      num_workers=0, generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def mlm_eval(model, ds, tok, a):
    model.eval()
    s, n = 0.0, 0
    for batch in mlm_loader(ds, tok, a):
        batch = {k: v.cuda() for k, v in batch.items()}
        cnt = int((batch["labels"] != -100).sum())
        with autocast():
            loss = model(**batch).loss
        s, n = s + loss.item() * cnt, n + cnt
    return s / n


def run_tapt(a):
    L = RunLog(a.run_dir, "tapt", a)
    try:
        seed_all(a.seed)
        fit, dev = read_split_ids(a.train_ids), read_split_ids(a.eval_ids)
        assert not fit & dev, "fit/dev 중복"
        tok = AutoTokenizer.from_pretrained(str(a.model_dir), local_files_only=True)
        tok.padding_side = tok.truncation_side = "right"
        ds = []
        for ids, role in ((fit, "fit"), (dev, "dev")):
            dl = load_dialogues(a.data_root / "train/label", ids)
            d = TokDataset([concat_texts(x.texts) for x in dl], [[] for _ in dl], tok, a.max_length)
            L.info(f"{role}: 통화 {len(d)} | 토큰 {d.n_tokens():,} | {a.max_length}토큰 초과 절단 {d.truncated}")
            ds.append(d)
        L.write_json("inputs.json", {"model": str(a.model_dir), "model_manifest": model_manifest(a.model_dir),
                                     "train_ids": {"path": str(a.train_ids), "sha256": sha256(a.train_ids), "n": len(ds[0])},
                                     "eval_ids": {"path": str(a.eval_ids), "sha256": sha256(a.eval_ids), "n": len(ds[1])}})
        model = AutoModelForMaskedLM.from_pretrained(str(a.model_dir), local_files_only=True, dtype=torch.float32).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        batches = math.ceil(len(ds[0]) / a.batch_size)
        total = math.ceil(batches / a.grad_accum) * a.epochs
        if a.max_steps:
            total = min(total, a.max_steps)
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
        L.info(f"모델 파라미터 {sum(p.numel() for p in model.parameters()):,} | 총 step {total} | warmup {int(0.06 * total)}")
        step, best, best_ep, t_run = 0, float("inf"), 0, time.time()
        for ep in range(1, a.epochs + 1):
            model.train()
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            data = mlm_loader(ds[0], tok, a, ep)
            es, en, gs, gn, t_win, tok_win = 0.0, 0, 0.0, 0, time.time(), 0
            for i, batch in enumerate(data):
                batch = {k: v.cuda() for k, v in batch.items()}
                cnt = int((batch["labels"] != -100).sum())
                tok_win += int(batch["attention_mask"].sum())
                with autocast():
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"MLM 손실 비유한 (epoch {ep}, batch {i})")
                (loss * cnt).backward()
                gs, gn = gs + loss.item() * cnt, gn + cnt
                if (i + 1) % a.grad_accum and i + 1 != len(data):
                    continue
                for p in model.parameters():   # 누적 배치를 실제 마스크 토큰 수로 정규화
                    if p.grad is not None:
                        p.grad.div_(gn)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("MLM gradient 비유한")
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step <= 10:
                    L.info(f"[orig] step {step} train_mlm_loss {gs / gn:.6f} masked_tokens {gn}")
                L.event("step", step=step, epoch=ep, train_mlm_loss=gs / gn, masked_tokens=gn,
                        lr=opt.param_groups[0]["lr"], grad_norm=float(norm))
                if step % a.log_every == 0 or step == 1:
                    dt = time.time() - t_win
                    L.info(f"[tapt] ep{ep} step {step}/{total} | mlm {gs / gn:.4f} | lr {opt.param_groups[0]['lr']:.3e} | "
                           f"gnorm {float(norm):.3f} | {a.log_every / dt if step > 1 else 0:.2f} step/s | {tok_win / dt:,.0f} tok/s | "
                           f"ETA {fmt_dur((time.time() - t_run) / step * (total - step))} | {gpu_mem()}")
                    t_win, tok_win = time.time(), 0
                es, en, gs, gn = es + gs, en + gn, 0.0, 0
                if a.stop_after and step >= a.stop_after:   # 진단: 스케줄은 그대로 두고 여기서 멈춤(재현 대조)
                    L.info(f"--stop-after {a.stop_after} 도달 → 진단 종료")
                    L.close(status="diagnostic_stop")
                    return None
                if step >= total:
                    break
            dev_loss = mlm_eval(model, ds[1], tok, a)
            L.info(f"[tapt] epoch {ep} 끝 | train mlm {es / en:.4f} | dev mlm {dev_loss:.6f} | {gpu_mem()}")
            L.event("epoch", epoch=ep, step=step, train_epoch_mlm_loss=es / en, dev_mlm_loss=dev_loss, **gpu_mem())
            if dev_loss < best:   # 선택 지표: dev MLM 손실(원본과 같음)
                best, best_ep = dev_loss, ep
                torch.save({"model_state": model.state_dict(), "epoch": ep}, a.run_dir / "best.pt")
            if step >= total:
                break
        model.load_state_dict(torch.load(a.run_dir / "best.pt", map_location="cpu", weights_only=True)["model_state"])
        out = a.run_dir / "adapted_model"
        model.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        L.info(f"[tapt] best epoch {best_ep} dev mlm {best:.6f} → {out}")
        L.write_json("result.json", {"best_epoch": best_ep, "best_dev_mlm_loss": best, "steps": step})
        L.close({"adapted_model": out / "model.safetensors", "best_pt": a.run_dir / "best.pt"})
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise
    return a.run_dir / "adapted_model"


class HxModel(nn.Module):
    """RoBERTa [CLS] → Dropout → Linear(9). pooler 미사용(MLM 체크포인트에 없음)."""

    def __init__(self, config, n_out=9, pretrained=None):
        super().__init__()
        kw = {"add_pooling_layer": False, "attn_implementation": "sdpa"}
        self.encoder = (AutoModel.from_config(config, **kw) if pretrained is None else
                        AutoModel.from_pretrained(str(pretrained), config=config, local_files_only=True, dtype=torch.float32, **kw))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, n_out)
        nn.init.normal_(self.classifier.weight, std=config.initializer_range)
        nn.init.zeros_(self.classifier.bias)
        self.n_out = n_out

    def forward(self, input_ids, attention_mask, **_):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(h[:, 0]))


def save_hx(path, model, max_length, meta):
    tmp = Path(path).with_suffix(".tmp")
    torch.save({"format": "hx_v1", "config": model.encoder.config.to_dict(), "model_state": model.state_dict(),
                "n_out": model.n_out, "classes": SYMPTOMS, "max_length": max_length, **meta}, tmp)
    tmp.replace(path)


def load_hx(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck.get("format") == "hx_v1" and ck["classes"] == SYMPTOMS, f"hx 체크포인트 아님: {path}"
    cfg = dict(ck["config"])
    model = HxModel(AutoConfig.for_model(cfg.pop("model_type"), **cfg), ck["n_out"])   # 원본과 같은 난수 소비(from_config)
    model.load_state_dict(ck["model_state"], strict=True)
    return model.cuda(), int(ck["max_length"]), ck


def tokenizer_dir_of(ckpt: Path) -> str:
    """체크포인트 폴더의 토크나이저 위치(이 파일: hx_meta.json, 키트 hx_train 원본: config.json의 tokenizer_dir)."""
    for name in ("hx_meta.json", "config.json"):
        f = Path(ckpt).parent / name
        if f.is_file() and "tokenizer_dir" in (d := json.loads(f.read_text())):
            return d["tokenizer_dir"]
    return str(Path(ckpt).parent / "tokenizer")


def sample_texts(dialogues, mode, k, epoch, seed):
    """full: 통화 전체. prefix: 통화마다 t ~ U{1..N}을 K번 독립 추출(rng = Random(seed + 1,000,003·epoch))."""
    if mode == "full":
        return [concat_texts(d.texts) for d in dialogues], [d.labels for d in dialogues], []
    rng = random.Random(seed + 1_000_003 * epoch)
    texts, labels, manifest = [], [], []
    for d in dialogues:
        n = len(d.texts)
        for _ in range(k):
            t = rng.randint(1, n)
            texts.append(concat_texts(d.texts[:t]))
            labels.append(list(d.labels))
            manifest.append((d.label_file, t, n))
    return texts, labels, manifest


def run_hx(a, mode):
    L = RunLog(a.run_dir, mode, a)
    try:
        seed_all(a.seed)
        train_ids = read_split_ids(a.train_ids)
        assert not train_ids & read_split_ids(a.forbid_ids), "학습 목록이 dev와 겹침"
        tok_src = a.model_dir if mode == "full" else tokenizer_dir_of(a.init_ckpt)
        tok = AutoTokenizer.from_pretrained(str(tok_src), local_files_only=True)
        tok.padding_side = tok.truncation_side = "right"
        tok.save_pretrained(a.run_dir / "tokenizer")
        dialogues = load_dialogues(a.data_root / "train/label", train_ids)
        y = np.array([d.labels for d in dialogues], dtype=np.float64)
        pi = y.mean(0).clip(1e-4, 1 - 1e-4)
        pos_weight = torch.tensor(np.sqrt((1 - pi) / pi), dtype=torch.float32).cuda()
        L.info(f"학습 통화 {len(dialogues)} | 양성 비율 {dict(zip(SYMPTOMS, pi.round(4).tolist(), strict=False))}")
        L.info(f"pos_weight √((1−π)/π) {dict(zip(SYMPTOMS, pos_weight.cpu().numpy().round(4).tolist(), strict=False))}")
        L.write_json("inputs.json", {"start": str(a.model_dir or a.init_ckpt),
                                     "start_sha256": sha256(a.init_ckpt) if a.init_ckpt else model_manifest(a.model_dir),
                                     "train_ids": {"path": str(a.train_ids), "sha256": sha256(a.train_ids), "n": len(dialogues)},
                                     "forbid_ids_sha256": sha256(a.forbid_ids)})
        (a.run_dir / "hx_meta.json").write_text(json.dumps({"tokenizer_dir": str((a.run_dir / "tokenizer").resolve())}))
        if mode == "full":
            model = HxModel(AutoConfig.from_pretrained(str(a.model_dir), local_files_only=True), 9, a.model_dir).cuda()
        else:
            model, _, ck = load_hx(a.init_ckpt)
            L.info(f"출발 체크포인트 {a.init_ckpt} (epoch {ck.get('epoch')}, step {ck.get('step')})")
        decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "LayerNorm" not in n]
        no_decay = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "LayerNorm" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
        per_epoch = math.ceil(len(dialogues) * (a.k_prefix if mode == "prefix" else 1) / a.batch_size)
        total = per_epoch * a.epochs
        if a.max_steps:
            total = min(total, a.max_steps)
        warm = max(1, int(round(total * a.warmup)))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        L.info(f"총 step {total} (epoch당 {per_epoch}) | warmup {warm} | SAM ρ {a.sam_rho} | 파라미터 {sum(p.numel() for p in model.parameters()):,}")
        collate, step, t_run = PadCollator(tok), 0, time.time()
        for ep in range(1, a.epochs + 1):
            if step >= total:
                break
            texts, labels, manifest = sample_texts(dialogues, mode, a.k_prefix, ep, a.seed)
            if manifest:
                (a.run_dir / f"prefixes_epoch_{ep}.csv").write_text(
                    "label_file,t,n\n" + "".join(f"{f},{t},{n}\n" for f, t, n in manifest))
                ts = np.array([t for _, t, _ in manifest]); ns = np.array([n for _, _, n in manifest])
                L.info(f"epoch {ep} 접두 표본 {len(manifest)} | t 평균 {ts.mean():.2f} | t/N 평균 {(ts / ns).mean():.3f}")
            data = TokDataset(texts, labels, tok, a.max_length)
            L.info(f"epoch {ep} 표본 {len(data)} | 토큰 {data.n_tokens():,} | {a.max_length}토큰 초과 절단 {data.truncated}")
            L.event("epoch_data", epoch=ep, samples=len(data), truncated=data.truncated, tokens=data.n_tokens())
            sampler = LengthBatchSampler(data, a.batch_size, shuffle=True, seed=a.seed)
            sampler.set_epoch(ep - 1)
            loader = DataLoader(data, batch_sampler=sampler, collate_fn=collate, num_workers=0)
            model.train()
            torch.cuda.reset_peak_memory_stats()
            run_l, seen, win_l, win_n, t_win, tok_win = 0.0, 0, 0.0, 0, time.time(), 0
            for batch in loader:
                target = batch.pop("labels").cuda()
                inp = {k: v.cuda() for k, v in batch.items()}
                tok_win += int(inp["attention_mask"].sum())
                with autocast():
                    out = model(**inp)
                loss = nn.functional.binary_cross_entropy_with_logits(out.float(), target, pos_weight=pos_weight)
                loss.backward()
                sam_norm = float("nan")
                if a.sam_rho > 0:
                    with sam_perturb(model.parameters(), a.sam_rho) as g1:
                        sam_norm = float(g1)
                        opt.zero_grad(set_to_none=True)
                        with autocast():
                            out2 = model(**inp)
                        loss2 = nn.functional.binary_cross_entropy_with_logits(out2.float(), target, pos_weight=pos_weight)
                        loss2.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                n = len(target)
                run_l, seen, win_l, win_n = run_l + loss.item() * n, seen + n, win_l + loss.item() * n, win_n + n
                L.event("step", step=step, epoch=ep, loss=loss.item(), loss_sam=loss2.item() if a.sam_rho > 0 else None,
                        grad_norm_sam=float(norm), grad_norm_first=sam_norm, lr=sch.get_last_lr()[0], batch=n)
                if step % a.log_every == 0 or step == 1:
                    dt = time.time() - t_win
                    L.info(f"[{mode}] ep{ep} step {step}/{total} | loss(구간) {win_l / win_n:.4f} | loss(epoch 누적) {run_l / seen:.4f} | "
                           f"lr {sch.get_last_lr()[0]:.3e} | gnorm 1차 {sam_norm:.3f} SAM후 {float(norm):.3f} | "
                           f"{(a.log_every if step > 1 else 1) / dt:.2f} step/s | {tok_win / dt:,.0f} tok/s | "
                           f"ETA {fmt_dur((time.time() - t_run) / step * (total - step))} | {gpu_mem()}")
                    win_l, win_n, t_win, tok_win = 0.0, 0, time.time(), 0
                if step % 200 == 0:   # 원본 metrics.jsonl과 같은 지점(train/loss = epoch 누적 평균) — 재현 대조용
                    L.event("orig_compat", step=step, epoch=ep, **{"train/loss": run_l / seen, "train/lr": sch.get_last_lr()[0]})
                    L.info(f"[orig] step {step} train/loss {run_l / seen:.6f} train/lr {sch.get_last_lr()[0]:.6e}")
                if a.stop_after and step >= a.stop_after:
                    L.info(f"--stop-after {a.stop_after} 도달 → 진단 종료")
                    L.close(status="diagnostic_stop")
                    return None
                if step >= total:
                    break
            L.info(f"[{mode}] epoch {ep} 끝 | step {step} | loss {run_l / max(seen, 1):.5f} | {gpu_mem()}")
            L.event("epoch", epoch=ep, step=step, epoch_loss=run_l / max(seen, 1), **gpu_mem())
            save_hx(a.run_dir / f"epoch_{ep}.pt", model, a.max_length, {"epoch": ep, "step": step})
        final = a.run_dir / "final.pt"
        final.unlink(missing_ok=True)
        os.link(a.run_dir / f"epoch_{ep}.pt", final)
        L.write_json("result.json", {"steps": step, "final": str(final)})
        L.close({"final_pt": final})
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise
    return a.run_dir / "final.pt"


@torch.inference_mode()
def predict_prefixes(model, tok, ids, budget=16384):
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.zeros((len(ids), model.n_out), dtype=np.float32)
    model.eval()
    i = 0
    while i < len(order):
        longest = len(ids[order[min(i + 1, len(order) - 1)]])
        j = i
        while j < len(order) and (j - i + 1) * max(longest, len(ids[order[j]])) <= budget:
            longest = max(longest, len(ids[order[j]]))
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        batch = tok.pad([{"input_ids": ids[k]} for k in idx], padding=True, return_tensors="pt")
        with autocast():
            logits = model(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
        out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
        i = j
    return out


def f1_run_export(a):
    L = RunLog(a.run_dir, "export", a)
    try:
        model, max_length, ck = load_hx(a.ckpt)
        tok_dir = tokenizer_dir_of(a.ckpt)
        tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
        tok.padding_side = tok.truncation_side = "right"
        dev_ids = {x.strip() for x in Path(a.eval_ids).read_text().split() if x.strip()}
        outs = {}
        for split, label_dir, ids in (("dev", a.data_root / "train/label", dev_ids), ("val", a.data_root / "valid/label", None)):
            t0 = time.time()
            files, n_utt, _ = ledger_targets(label_dir, ids)
            seqs = []
            for f in files:
                raw = json.loads((label_dir / f).read_text(encoding="utf-8"))
                utts = sorted(raw.get("utterances") or [], key=lambda u: (int(u.get("startAt", 0)), int(u.get("endAt", 0))))
                texts = [str(u.get("text", "")) for u in utts]
                for t in range(1, len(texts) + 1):   # 시점 t: 앞 t개 발화만
                    seqs.append(tok.encode(concat_texts(texts[:t]), truncation=True, max_length=max_length))
            probs = predict_prefixes(model, tok, seqs)
            path = a.run_dir / f"{split}.npz"
            np.savez_compressed(path, label_files=np.array(files), n_utt=n_utt, probs=probs[:, :9].astype(np.float16),
                                meta=json.dumps({"model": "F1 KLUE RoBERTa-large M3-2 재현", "ckpt": str(a.ckpt),
                                                 "max_length": max_length, "split": split, "classes": SYMPTOMS}, ensure_ascii=False))
            outs[split] = path
            L.info(f"[export] {split}: 통화 {len(files)} | 접두 {len(seqs)} | 512 초과 접두 {sum(len(s) >= max_length for s in seqs)} | "
                   f"평균 확률 {probs.mean():.4f} | {fmt_dur(time.time() - t0)} → {path}")
            L.event("export", split=split, calls=len(files), prefixes=len(seqs), mean_prob=float(probs.mean()))
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


# =========================================================================== F2 블록 인과 LAAT (f2_laat.py)
S9 = ["열상", "복통", "어지러움", "호흡곤란", "고열", "구토", "전신쇠약", "두통", "오심"]          # 원본 학습 열 순서


TH = 0.5


F2_PAD = None


def f2_base(x):
    return x.split("_")[0]


def f2_utt_text(t):
    """원본 parquet 경로의 fillna("").astype(str)와 같다."""
    return "" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)


def f2_load_train_rows(tok, a, L):
    """원본 load_calls와 같은 행 순서·토큰: train 폴더 → valid 폴더(각 파일명 오름차순), 원본 symptom이 빈 통화 제외,
    발화는 startAt 기준 안정 정렬(원본 json 순서 유지), call_id = 파일명 '_' 앞부분, fold = fit/dev/valid."""
    fit = {f2_base(x) for x in Path(a.train_ids).read_text().split()}
    dev = {f2_base(x) for x in Path(a.eval_ids).read_text().split()}
    rows, texts, owners = [], [], []
    for split, d in (("train", a.data_root / "train/label"), ("valid", a.data_root / "valid/label")):
        for path in sorted(Path(d).glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            sym = list(raw.get("symptom") or [])
            if not sym:
                continue
            cid = path.stem.split("_")[0]
            fold = "valid" if split == "valid" else ("dev" if cid in dev else ("fit" if cid in fit else None))
            assert fold is not None, f"분할에 없는 통화 {cid}"
            us = sorted(raw.get("utterances") or [], key=lambda u: (float("inf") if u.get("startAt") is None else u["startAt"]))
            rows.append(dict(call_id=cid, fold=fold, y=np.array([int(s in sym) for s in S9], np.float32), n=len(us)))
            for u in us:
                texts.append(f2_utt_text(u.get("text")))
                owners.append(len(rows) - 1)
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    for r in rows:
        r["utts"] = []
    for o, x in zip(owners, ids, strict=True):
        rows[o]["utts"].append(x)
    L.info(f"통화 {len(rows)} (원본 symptom 비어 있는 통화 제외) | 발화 {len(texts):,}")
    return rows


def f2_encode(utts, cls_id, maxlen):
    """[CLS] + 발화 토큰들 (maxlen까지). seg = 발화 번호(CLS 0), ends = 발화별 마지막 토큰 위치."""
    ids, seg, ends = [cls_id], [0], []
    for t, u in enumerate(utts):
        room = maxlen - len(ids)
        if room > 0:
            take = u[:room]
            ids += take
            seg += [t + 1] * len(take)
        ends.append(len(ids) - 1)
    return ids, seg, ends


def f2_collate(batch):
    B, L_, T = len(batch), max(len(b["ids"]) for b in batch), max(len(b["ends"]) for b in batch)
    ids = torch.full((B, L_), F2_PAD, dtype=torch.long)
    seg = torch.full((B, L_), 10 ** 6, dtype=torch.long)   # 패딩은 아주 뒤 발화
    valid = torch.zeros(B, L_, dtype=torch.bool)
    ends = torch.zeros(B, T, dtype=torch.long)
    tmask = torch.zeros(B, T, dtype=torch.bool)
    for i, b in enumerate(batch):
        n, m = len(b["ids"]), len(b["ends"])
        ids[i, :n] = torch.tensor(b["ids"])
        seg[i, :n] = torch.tensor(b["seg"])
        valid[i, :n] = True
        ends[i, :m] = torch.tensor(b["ends"])
        tmask[i, :m] = True
    return dict(ids=ids, seg=seg, valid=valid, ends=ends, tmask=tmask, y=torch.tensor(np.stack([b["y"] for b in batch])))


class StreamLAAT(torch.nn.Module):
    def __init__(self, name, att_dim):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, attn_implementation="sdpa")
        d = self.enc.config.hidden_size
        self.drop = torch.nn.Dropout(0.1)
        self.W = torch.nn.Linear(d, att_dim, bias=False)
        self.U = torch.nn.Linear(att_dim, 9, bias=False)
        self.out_w = torch.nn.Parameter(torch.empty(9, d))
        self.out_b = torch.nn.Parameter(torch.zeros(9))
        torch.nn.init.xavier_uniform_(self.W.weight)
        torch.nn.init.xavier_uniform_(self.U.weight)
        torch.nn.init.xavier_uniform_(self.out_w)

    def head_params(self):
        return [self.W.weight, self.U.weight, self.out_w, self.out_b]

    def forward(self, ids, seg, valid, ends, **_):
        allow = (seg[:, None, :] <= seg[:, :, None]) & valid[:, None, :]          # 블록 인과 마스크
        mask4d = torch.zeros(allow.shape, dtype=torch.float32, device=ids.device).masked_fill(
            ~allow, torch.finfo(torch.float32).min)[:, None]
        h = self.drop(self.enc(input_ids=ids, attention_mask=mask4d).last_hidden_state).float()
        s = self.U(torch.tanh(self.W(h))).transpose(1, 2)                         # (B,9,L) 토큰 점수
        upto = (torch.arange(ids.shape[1], device=ids.device)[None, None, :] <= ends[:, :, None]) & valid[:, None, :]
        att = torch.softmax(s[:, None].masked_fill(~upto[:, :, None, :], float("-inf")), -1)
        v = torch.einsum("btkl,bld->btkd", att, h)                                # 시점·증상별 누적 가중평균
        return (v * self.out_w).sum(-1) + self.out_b                              # (B,T,9)


@torch.no_grad()
def f2_predict(net, items):
    net.eval()
    P, Y, cid, w, last = [], [], [], [], []
    k = 0
    for i in range(0, len(items), 16):
        b = f2_collate(items[i:i + 16])
        g = {x: b[x].cuda() for x in ("ids", "seg", "valid", "ends")}
        with torch.autocast("cuda", torch.bfloat16):
            p = torch.sigmoid(net(**g)).float().cpu().numpy()
        for j, it in enumerate(items[i:i + 16]):
            T = len(it["ends"])
            P.append(p[j, :T]); Y.append(np.repeat(it["y"][None], T, 0))
            cid += [k] * T; w += [1.0 / T] * T
            k += 1
            last.append(len(cid) - 1)
    return np.concatenate(P), np.concatenate(Y), np.array(cid), np.array(w), np.array(last)


def f2_report(items, net):
    """원본 report와 같은 지표. jacc_top1 = 공식 4-1 식(p≥.5, 비면 최고 1개) — 원본의 epoch 선택 기준."""
    P, Y, cid, w, last = f2_predict(net, items)
    pred, pos = P >= TH, Y == 1
    W = w[:, None]
    tp, fp, fn = (W * (pred & pos)).sum(0), (W * (pred & ~pos)).sum(0), (W * (~pred & pos)).sum(0)
    r = {"A_macro": float((2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)).mean())}
    pl, yl = P[last] >= TH, Y[last] == 1
    tpl, fpl, fnl = (pl & yl).sum(0), (pl & ~yl).sum(0), (~pl & yl).sum(0)
    f1l = 2 * tpl / np.maximum(2 * tpl + fpl + fnl, 1)
    r["last_moment_macro"] = float(f1l.mean())
    r["last_moment_per_class"] = dict(zip(S9, f1l.round(4).tolist(), strict=False))
    top = pred.copy()
    top[np.arange(len(P)), P.argmax(1)] |= ~top.any(1)
    r["jacc_top1"] = float(pd.Series((top & pos).sum(1) / (top | pos).sum(1)).groupby(cid).mean().mean())
    r["jacc_p05"] = float(pd.Series((pred & pos).sum(1) / (pred | pos).sum(1)).groupby(cid).mean().mean())
    return r


@torch.no_grad()
def f2_check_stream(net, items, n):
    """앞 t개 발화만 넣어 다시 계산한 확률 == 전체 forward의 t번째 확률인지(미래 정보 누수 검사). fp32."""
    net.eval()
    rng, worst = np.random.default_rng(0), 0.0
    for it in items[:n]:
        full = torch.sigmoid(net(**{k: v.cuda() for k, v in f2_collate([it]).items() if k != "y"}))[0]
        T = len(it["ends"])
        for t in sorted({0, T // 2, T - 1, int(rng.integers(T))}):
            e = it["ends"][t]
            pre = dict(ids=it["ids"][:e + 1], seg=it["seg"][:e + 1], ends=it["ends"][:t + 1], y=it["y"])
            pp = torch.sigmoid(net(**{k: v.cuda() for k, v in f2_collate([pre]).items() if k != "y"}))[0, t]
            worst = max(worst, (pp - full[t]).abs().max().item())
    return worst


def f2_run_train(a):
    global F2_PAD
    L = RunLog(a.run_dir, "train", a)
    try:
        torch.manual_seed(a.seed)            # 원본과 같은 시점에 시드(토크나이저 적재 전)
        np.random.seed(a.seed)
        tok = AutoTokenizer.from_pretrained(str(a.model))
        F2_PAD = tok.pad_token_id
        rows = f2_load_train_rows(tok, a, L)
        for r in rows:
            r["ids"], r["seg"], r["ends"] = f2_encode(r["utts"], tok.cls_token_id, a.maxlen)
            assert len(r["ends"]) == r["n"]
        folds = {f: [r for r in rows if r["fold"] == f] for f in ("fit", "dev", "valid")}
        if a.smoke:
            folds = {f: v[:a.smoke] for f, v in folds.items()}
        n_over = sum(r["ends"][-1] == r["ends"][-2] if len(r["ends"]) > 1 else 0 for r in folds["fit"])
        L.info(f"fold 크기 { {f: len(v) for f, v in folds.items()} } | fit 중 {a.maxlen}토큰 넘어 뒷부분이 잘린 통화 {n_over}")
        lens = np.array([len(r["ids"]) for r in folds["fit"]])
        L.info(f"fit 입력 길이 평균 {lens.mean():.1f} / 중앙 {np.median(lens):.0f} / 최대 {lens.max()}")
        pi = np.stack([r["y"] for r in folds["fit"]]).mean(0)
        pw = torch.tensor(((1 - pi) / pi) ** a.pos_weight, dtype=torch.float32, device="cuda")
        L.info(f"양성 비율(S9 순) {dict(zip(S9, pi.round(4).tolist(), strict=False))} | pos_weight {dict(zip(S9, pw.cpu().numpy().round(4).tolist(), strict=False))}")
        L.write_json("inputs.json", {"model": str(a.model), "model_config_sha256": sha256(Path(a.model) / "config.json"),
                                     "train_ids_sha256": sha256(a.train_ids), "eval_ids_sha256": sha256(a.eval_ids),
                                     "folds": {f: len(v) for f, v in folds.items()}})
        net = StreamLAAT(str(a.model), a.att_dim).cuda()
        hp = {id(p) for p in net.head_params()}
        opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hp], "lr": a.lr},
                                 {"params": net.head_params(), "lr": a.lr * a.head_lr_mult}], weight_decay=0.01)
        dl = DataLoader(folds["fit"], batch_size=a.bs, shuffle=True, collate_fn=f2_collate, num_workers=2)
        steps = len(dl) * a.epochs // a.accum
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        L.info(f"파라미터 {sum(p.numel() for p in net.parameters()):,} | batch {a.bs}×누적 {a.accum} | 반복/epoch {len(dl)} | "
               f"총 optimizer step {steps} | warmup {int(0.06 * steps)} | SAM ρ {a.sam_rho}")

        def batch_loss(b):
            with torch.autocast("cuda", torch.bfloat16):
                logit = net(**b)
            y = b["y"][:, None, :].expand_as(logit)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw, reduction="none").mean(-1)
            tm = b["tmask"].float()
            return ((loss * tm).sum(1) / tm.sum(1)).mean() / a.accum   # 통화 안 시점 평균 → 배치 통화 평균

        params = [p for p in net.parameters() if p.requires_grad]
        best, best_state, best_ep, hist, t0, ostep = -1.0, None, 0, [], time.time(), 0
        for ep in range(1, a.epochs + 1):
            net.train()
            torch.cuda.reset_peak_memory_stats()
            buf, t_win, win_l, win_n, ep_l, ep_n = [], time.time(), 0.0, 0, 0.0, 0
            for it, b in enumerate(dl):
                b = {k: v.cuda() for k, v in b.items()}
                loss = batch_loss(b)
                loss.backward()
                buf.append(b)
                lv = loss.item() * a.accum
                win_l, win_n, ep_l, ep_n = win_l + lv, win_n + 1, ep_l + lv, ep_n + 1
                if (it + 1) % a.accum == 0:
                    g1 = float("nan")
                    if a.sam_rho > 0:   # 누적 기울기 방향으로 ρ 이동 → 버퍼의 배치들로 기울기 재계산 → 원위치
                        gn = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None]))
                        g1 = float(gn)
                        eps = []
                        with torch.no_grad():
                            for p in params:
                                e = None if p.grad is None else p.grad * (a.sam_rho / (gn + 1e-12))
                                if e is not None:
                                    p.add_(e)
                                eps.append(e)
                        opt.zero_grad()
                        for bb in buf:
                            batch_loss(bb).backward()
                        with torch.no_grad():
                            for p, e in zip(params, eps, strict=False):
                                if e is not None:
                                    p.sub_(e)
                    gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step(); sch.step(); opt.zero_grad()
                    buf = []
                    ostep += 1
                    L.event("step", step=ostep, epoch=ep, it=it, loss=lv, grad_norm_first=g1, grad_norm_sam=float(gnorm),
                            lr_enc=opt.param_groups[0]["lr"], lr_head=opt.param_groups[1]["lr"])
                if it % 200 == 0:   # 원본과 같은 지점·같은 값(그 반복의 손실) — 재현 대조용
                    dt = time.time() - t_win
                    L.info(f"[train] ep{ep} it{it}/{len(dl)} loss {lv:.4f} (구간 평균 {win_l / win_n:.4f}) | step {ostep}/{steps} | "
                           f"lr {opt.param_groups[0]['lr']:.3e}/{opt.param_groups[1]['lr']:.3e} | {win_n / dt:.2f} it/s | "
                           f"ETA(학습) {fmt_dur((time.time() - t0) / max(ostep, 1) * (steps - ostep))} | {gpu_mem()}")
                    L.event("orig_compat", epoch=ep, it=it, loss=lv)
                    t_win, win_l, win_n = time.time(), 0.0, 0
                    if a.stop_after_it and ep == 1 and it >= a.stop_after_it:   # 진단: 원본 로그와 대조 후 멈춤
                        L.info(f"--stop-after-it {a.stop_after_it} 도달 → 진단 종료")
                        L.close(status="diagnostic_stop")
                        return
            r = f2_report(folds["dev"], net)
            hist.append(dict(epoch=ep, dev=r))
            L.info(f"[dev ep{ep}] 공식4-1 top1 {r['jacc_top1']:.4f} | 엄격 p≥0.5 {r['jacc_p05']:.4f} | A {r['A_macro']:.4f} | "
                   f"통화 끝 macro {r['last_moment_macro']:.4f} | 학습 손실(epoch 평균) {ep_l / ep_n:.4f} | {gpu_mem()}")
            L.info(f"[dev ep{ep}] 통화 끝 증상별 F1 {r['last_moment_per_class']}")
            L.event("epoch", epoch=ep, train_loss=ep_l / ep_n, **{f"dev_{k}": v for k, v in r.items() if not isinstance(v, dict)}, **gpu_mem())
            if r[a.select] > best:
                best, best_ep = r[a.select], ep
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        L.info(f"dev {a.select} 최고 epoch {best_ep} ({best:.4f})")
        worst = f2_check_stream(net, folds["dev"], a.check_stream) if a.check_stream else None
        if worst is not None:
            L.info(f"[f2_check_stream] dev 통화 {a.check_stream}개, 접두 입력 vs 전체 입력 최대 확률 차 {worst:.2e} "
                   f"({'OK' if worst < 1e-4 else '불일치! TF32·마스크 확인'})")
        ck = a.run_dir / f"seed{a.seed}.pt"
        torch.save(dict(state=best_state, labels=S9, maxlen=a.maxlen, att_dim=a.att_dim, model=str(a.model), epoch=best_ep,
                        head="laat", aux=[], neg=False, hx=False, haz=False, audio=False, speaker=0), ck)
        L.write_json("result.json", dict(best_epoch=best_ep, select=a.select, best=best, epochs=hist, check_stream_max_diff=worst,
                                         sec=time.time() - t0))
        L.close({"ckpt": ck})
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


def f2_run_export(a):
    global F2_PAD
    L = RunLog(a.run_dir, "export", a)
    try:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        assert ck["labels"] == S9 and ck["head"] == "laat"
        tok = AutoTokenizer.from_pretrained(ck["model"])
        F2_PAD = tok.pad_token_id
        net = StreamLAAT(ck["model"], ck["att_dim"])
        net.load_state_dict(ck["state"])
        net = net.cuda()
        L.info(f"체크포인트 {a.ckpt} (sha256 {sha256(a.ckpt)[:16]}…, epoch {ck['epoch']})")
        dev_ids = {x.strip() for x in Path(a.eval_ids).read_text().split() if x.strip()}
        outs = {}
        for split, label_dir, ids in (("dev", a.data_root / "train/label", dev_ids), ("val", a.data_root / "valid/label", None)):
            t0 = time.time()
            files, n_utt, _ = ledger_targets(label_dir, ids)
            items = []
            for fn, n in zip(files, n_utt, strict=False):
                d = json.loads((label_dir / fn).read_text(encoding="utf-8"))
                us = sorted(d["utterances"], key=lambda q: (q["startAt"], q["endAt"]))
                assert len(us) == n
                ids_ = tok([str(q.get("text") or "") for q in us], add_special_tokens=False)["input_ids"]
                it = dict(y=np.zeros(9, np.float32))
                it["ids"], it["seg"], it["ends"] = f2_encode(ids_, tok.cls_token_id, ck["maxlen"])
                items.append(it)
            P = f2_predict(net, items)[0][:, [S9.index(s) for s in SYMPTOMS]]   # 팀 공통 증상 순서로 재배열
            path = a.run_dir / f"{split}.npz"
            np.savez_compressed(path, label_files=np.array(files), n_utt=n_utt.astype(np.int32), probs=P.astype(np.float16),
                                meta=json.dumps(dict(model="F2 klue/roberta-large 블록 인과 + 인과 LAAT", ckpt=str(a.ckpt),
                                                     epoch=ck["epoch"], input="발화 텍스트 (startAt,endAt) 순, 512 tok"), ensure_ascii=False))
            outs[split] = path
            L.info(f"[export] {split}: 통화 {len(files)} | 시점 {int(n_utt.sum())} | 평균 확률 {P.mean():.4f} | {fmt_dur(time.time() - t0)} → {path}")
            L.event("export", split=split, calls=len(files), moments=int(n_utt.sum()), mean_prob=float(P.mean()))
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


# =========================================================================== F3b Qwen3-1.7B 스트리밍 (f3_qwen17_stream.py)
F3_PROMPT = ("다음은 119 구급 신고 전화의 대화 전사다. 환자의 증상을 판단한다. "
                  "증상 후보: 고열, 구토, 두통, 복통, 어지러움, 열상, 오심, 전신쇠약, 호흡곤란.\n대화:")


def f3_build(label_dir, ids, tok, prompt_ids, cap, sep):
    """통화마다 토큰열(지시문 + sep+발화…)과 발화 끝 위치. 발화는 (startAt, endAt) 순, cap 넘은 뒤 발화는 마지막 위치."""
    files, n_utt, gold = ledger_targets(label_dir, ids)
    items = []
    for fn, g in zip(files, gold, strict=False):
        d = json.loads((Path(label_dir) / fn).read_text(encoding="utf-8"))
        us = sorted(d["utterances"], key=lambda q: (q["startAt"], q["endAt"]))
        ids_, ends = list(prompt_ids), []
        for q in us:
            t = tok(sep + str(q.get("text") or ""), add_special_tokens=False)["input_ids"] or [tok.eos_token_id]
            ids_ += t
            ends.append(min(len(ids_), cap) - 1)
        items.append(dict(ids=ids_[:cap], ends=ends, y=g.astype(np.float32)))
    return files, n_utt, gold, items


def f3_dev_metrics(n_utt, gold, P):
    on = P >= 0.5
    top = on.copy()
    e = ~top.any(1)
    top[np.where(e)[0], P[e].argmax(1)] = True
    last = np.cumsum(n_utt) - 1
    pl = P[last] >= 0.5
    tp, fp, fn = (gold & pl).sum(0), (~gold & pl).sum(0), (gold & ~pl).sum(0)
    keep = (tp + fp + fn) > 0
    f1 = np.where(keep, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0)
    return {"top1_41": float(per_call_41(n_utt, gold, top).mean()), "strict_41": float(per_call_41(n_utt, gold, on).mean()),
            "fullcall_mf1": float(f1[keep].mean()), "fullcall_f1_per_class": dict(zip(SYMPTOMS, f1.round(4).tolist(), strict=False))}


def f3_run(a):
    """F3b 학습: epoch마다 dev·valid 확률과 LoRA 저장, use_epoch(2)를 {dev,val}.npz로."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA가 필요합니다.")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)   # 원본과 같은 시점(토크나이저 적재 전)
    L = RunLog(a.run_dir, "f3", a)
    try:
        tok = AutoTokenizer.from_pretrained(str(a.model))
        prompt_ids = tok(a.prompt, add_special_tokens=False)["input_ids"] if a.prompt else []
        cap = len(prompt_ids) + a.maxlen
        L.info(f"지시문 {len(prompt_ids)}토큰 {a.prompt!r} | 구분자 {a.sep!r} | 입력 한도 {cap}토큰")
        fit_ids = {x.strip() for x in open(a.train_ids) if x.strip()}
        dev_ids = {x.strip() for x in open(a.eval_ids) if x.strip()}
        assert not fit_ids & dev_ids
        _, _, _, fit = f3_build(a.data_root / "train/label", fit_ids, tok, prompt_ids, cap, a.sep)
        dev = f3_build(a.data_root / "train/label", dev_ids, tok, prompt_ids, cap, a.sep)
        val = f3_build(a.data_root / "valid/label", None, tok, prompt_ids, cap, a.sep)
        if a.smoke:
            fit = fit[:a.smoke]
        lens = np.array([len(it["ids"]) for it in fit])
        L.info(f"fit {len(fit)} / dev {len(dev[3])} / valid {len(val[3])} | {cap}토큰에서 잘린 fit 통화 "
               f"{sum(it['ends'][-1] == cap - 1 for it in fit)} | fit 길이 평균 {lens.mean():.0f} 최대 {lens.max()}")
        L.write_json("inputs.json", {"model": str(a.model), "model_manifest": model_manifest(a.model),
                                     "train_ids_sha256": sha256(a.train_ids), "eval_ids_sha256": sha256(a.eval_ids),
                                     "n": {"fit": len(fit), "dev": len(dev[3]), "valid": len(val[3])}, "prompt_tokens": len(prompt_ids)})

        torch.zeros(1, device="cuda")   # 주 스레드에서 CUDA 컨텍스트 먼저(fGPU + transformers 5 스레드 적재)
        base = AutoModel.from_pretrained(str(a.model), dtype=torch.bfloat16, device_map={"": 0})
        lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        net = get_peft_model(base, lora)
        head = torch.nn.Linear(base.config.hidden_size, 9).cuda()
        torch.nn.init.zeros_(head.bias)
        torch.nn.init.normal_(head.weight, std=0.01)
        n_tr = sum(p_.numel() for p_ in net.parameters() if p_.requires_grad)
        L.info(f"학습 파라미터 LoRA {n_tr:,} + 헤드 {sum(p_.numel() for p_ in head.parameters()):,} / 전체 "
               f"{sum(p_.numel() for p_ in net.parameters()):,} | hidden {base.config.hidden_size} | {gpu_mem()}")

        def forward(it):
            h = net(input_ids=torch.tensor([it["ids"]], device="cuda")).last_hidden_state[0]
            return head(h[torch.tensor(it["ends"], device="cuda")].float())

        @torch.no_grad()
        def predict(items):
            net.eval()
            out = [torch.sigmoid(forward(it)).cpu().numpy() for it in items]
            net.train()
            return np.concatenate(out)

        pi = np.stack([it["y"] for it in fit]).mean(0)
        pw = torch.tensor(((1 - pi) / pi) ** a.pos_weight, dtype=torch.float32, device="cuda")
        L.info(f"양성 비율 {dict(zip(SYMPTOMS, pi.round(4).tolist(), strict=False))} | pos_weight {dict(zip(SYMPTOMS, pw.cpu().numpy().round(4).tolist(), strict=False))}")
        opt = torch.optim.AdamW([{"params": [p_ for p_ in net.parameters() if p_.requires_grad], "lr": a.lr},
                                 {"params": head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
        steps = len(fit) * a.epochs // a.accum
        sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
        L.info(f"총 optimizer step {steps} | warmup {int(0.03 * steps)} | 배치 통화 1 × 누적 {a.accum}")
        net.train()
        t0, run, ostep, seen = time.time(), 0.0, 0, 0
        win_l, win_n, win_tok, t_win = 0.0, 0, 0, time.time()
        outs = {}
        for ep in range(1, a.epochs + 1):
            order = list(range(len(fit)))
            random.shuffle(order)
            torch.cuda.reset_peak_memory_stats()
            ep_l = 0.0
            for k, i in enumerate(order):
                it = fit[i]
                z = forward(it)
                y = torch.from_numpy(it["y"]).cuda()[None].expand_as(z)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw)   # 통화 안 시점 평균
                (loss / a.accum).backward()
                lv = loss.item()
                run += lv; ep_l += lv; seen += 1
                win_l, win_n, win_tok = win_l + lv, win_n + 1, win_tok + len(it["ids"])
                if (k + 1) % a.accum == 0:
                    gn = torch.nn.utils.clip_grad_norm_([p_ for p_ in net.parameters() if p_.requires_grad] + list(head.parameters()), 1.0)
                    opt.step(); sch.step(); opt.zero_grad()
                    ostep += 1
                    L.event("step", step=ostep, epoch=ep, calls=k + 1, grad_norm=float(gn), lr_lora=opt.param_groups[0]["lr"],
                            lr_head=opt.param_groups[1]["lr"])
                if (k + 1) % a.log_every == 0:
                    dt = time.time() - t_win
                    L.info(f"[train] ep{ep} {k + 1}/{len(fit)} | loss(구간) {win_l / win_n:.4f} | step {ostep}/{steps} | "
                           f"lr {opt.param_groups[0]['lr']:.3e}/{opt.param_groups[1]['lr']:.3e} | {win_n / dt:.2f} 통화/s | "
                           f"{win_tok / dt:,.0f} tok/s | ETA(학습) {fmt_dur((time.time() - t0) / seen * (len(fit) * a.epochs - seen))} | {gpu_mem()}")
                    L.event("window", epoch=ep, calls=k + 1, loss=win_l / win_n, calls_per_s=win_n / dt, tok_per_s=win_tok / dt, **gpu_mem())
                    win_l, win_n, win_tok, t_win = 0.0, 0, 0, time.time()
                if (k + 1) % 400 == 0:   # 원본과 같은 줄(400통화 평균) — 재현 대조용
                    el = time.time() - t0
                    L.info(f"[orig] ep{ep} {k + 1}/{len(fit)} loss {run / 400:.4f} {el:.0f}s "
                           f"(에폭당 예상 {el / ((ep - 1) * len(fit) + k + 1) * len(fit) / 3600:.1f}h)")
                    L.event("orig_compat", epoch=ep, calls=k + 1, loss=run / 400)
                    run = 0.0
                if a.max_calls and ep == 1 and k + 1 >= a.max_calls:
                    L.info(f"--max-calls {a.max_calls} 도달 → 진단 종료")
                    L.close(status="diagnostic_stop")
                    return
            L.info(f"[train] epoch {ep} 끝 | 평균 손실 {ep_l / len(fit):.4f} | {gpu_mem()}")
            if ep == 1 and a.check_stream:
                worst = 0.0
                with torch.no_grad():
                    net.eval()
                    for it in dev[3][:a.check_stream]:
                        full = torch.sigmoid(forward(it))
                        t = len(it["ends"]) // 2
                        pre = dict(ids=it["ids"][:it["ends"][t] + 1], ends=it["ends"][:t + 1])
                        worst = max(worst, (torch.sigmoid(forward(pre)) - full[:t + 1]).abs().max().item())
                    net.train()
                L.info(f"[check_stream] dev 통화 {a.check_stream}개, 접두 vs 전체 최대 확률 차 {worst:.2e} (기준 ≤ 1e-2, bf16 길이별 수치 오차)")
                L.event("check_stream", max_diff=worst)
            od = a.run_dir / f"ep{ep}"
            od.mkdir(exist_ok=True)
            for name, (files, n_utt, gold, items) in (("dev", dev), ("valid", val)):
                tp = time.time()
                P = predict(items)
                save_probs(od / f"{name}.npz", files, n_utt, P, dict(model=f"{a.model} bf16 + LoRA r{a.r}", sep=a.sep, prompt=a.prompt,
                                                                     maxlen=a.maxlen, train="fit만", epoch=ep, seed=a.seed))
                msg = f"[predict ep{ep}] {name}: 통화 {len(files)} 시점 {int(n_utt.sum())} | {fmt_dur(time.time() - tp)}"
                if name == "dev":   # dev만 지표 기록(valid는 저장만 — 선택·비교에 쓰지 않음)
                    m = f3_dev_metrics(n_utt, gold, P)
                    msg += f" | 4-1 top1 {m['top1_41']:.4f} | 엄격 p≥.5 {m['strict_41']:.4f} | 통화 끝 mF1 {m['fullcall_mf1']:.4f}"
                    L.event("f3_dev_metrics", epoch=ep, **{k_: v for k_, v in m.items() if not isinstance(v, dict)})
                    L.info(f"[predict ep{ep}] dev 통화 끝 증상별 F1 {m['fullcall_f1_per_class']}")
                L.info(msg)
            ck = a.run_dir / f"lora_ep{ep}"
            net.save_pretrained(ck)
            torch.save(head.state_dict(), ck / "head.pt")
            L.info(f"[save] epoch {ep} → {od}, {ck} | 경과 {fmt_dur(time.time() - t0)}")
            if ep == a.use_epoch:
                shutil.copyfile(od / "dev.npz", a.run_dir / "dev.npz")
                shutil.copyfile(od / "valid.npz", a.run_dir / "val.npz")   # 결합 단계 이름 규칙(val)
                outs = {"dev": a.run_dir / "dev.npz", "val": a.run_dir / "val.npz",
                        "adapter": ck / "adapter_model.safetensors", "head": ck / "head.pt"}
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


# =========================================================================== AUX Qwen3-8B 생존분석 remhaz (a_qwen8b_remhaz.py)
KW = {"고열": r"열이|열나|열 나|열도|고열|미열|체온|뜨거", "구토": r"토하|토를|토했|토해|구토|게우|오바이트", "두통": r"머리|두통",
      "복통": r"배가|배를|배 아|복통|명치|아랫배|윗배", "어지러움": r"어지|어질|빙빙", "열상": r"찢|베였|베인|피가|피 나|출혈|상처",
      "오심": r"메스|울렁|속이 안 좋|토할 것|미식|구역", "전신쇠약": r"기운|힘이 없|힘없|못 일어|축 처|처져|기력", "호흡곤란": r"숨|호흡|헉헉"}


AUX_COLS = ["rem"] + [f"p5_{s}" for s in SYMPTOMS] + [f"q_{s}" for s in SYMPTOMS] + ["s"]


def remain(us, y):
    """시점 t 뒤에 첫 키워드 언급이 남은 정답 증상이 있나 (언급 없는 정답은 무시)."""
    f = [next((t for t, u in enumerate(us) if re.search(KW[k], u)), -1) for k, g in zip(SYMPTOMS, y, strict=True) if g]
    return (np.arange(len(us)) < max(f, default=-1)).astype(np.float32)


def hazlab(us, y):
    """증상별 첫 언급까지 남은 거리 이산 위험률 라벨. 반환 (구간, 사건, 위험 집합, 이미 언급됨) 각 [T, 9].
    언급 없는 정답은 통화 끝에서 중도절단. 마지막 값은 글만으로 계산(추론에도 씀)."""
    N = len(us)
    t = np.arange(N)[:, None]
    T = np.array([next((j for j, u in enumerate(us) if re.search(KW[k], u)), N) for k in SYMPTOMS])[None]
    risk = (y[None] > 0) & (T > t)
    ev = (T < N) & risk
    d = np.where(T < N, T - t, N - 1 - t)
    ns = np.where(ev, (d > 2).astype(int) + (d > 5) + (d > 10), (d >= 2).astype(int) + (d >= 5) + (d >= 10))
    return (ns * risk).astype(np.int64), ev.astype(np.float32), risk.astype(np.float32), (T <= t)


def aux_build(label_dir, ids, tok, maxlen, targets=True):
    """통화마다 토큰(" " + text, 발화 (startAt, endAt) 순), 발화 끝 위치, 정답, 보조 목표, '언급됨'[T,9]."""
    files, n_utt, gold = ledger_targets(label_dir, ids)
    items = []
    for fn, g in zip(files, gold, strict=True):
        d = json.loads((Path(label_dir) / fn).read_text(encoding="utf-8"))
        us = sorted(d["utterances"], key=lambda q: (q["startAt"], q["endAt"]))
        ids_, ends = [], []
        for q in us:
            t = tok(" " + str(q.get("text") or ""), add_special_tokens=False)["input_ids"] or [tok.eos_token_id]
            ids_ += t
            ends.append(min(len(ids_), maxlen) - 1)
        tx = [str(q.get("text") or "") for q in us]
        y = g.astype(np.float32)
        it = dict(ids=ids_[:maxlen], ends=ends, y=y, said=hazlab(tx, np.zeros(9))[3])
        if targets:
            it["rem"], it["hz"] = remain(tx, y), hazlab(tx, y)
        items.append(it)
    return files, n_utt, gold, items


def aux20(P, said):
    """46출력 확률 → 정지 특징 20열 [rem, p5 9, q 9, s 1]."""
    h = P[:, 10:].reshape(-1, 9, 4)
    p5 = 1 - (1 - h[..., 0]) * (1 - h[..., 1])
    qq = P[:, :9] * ~said * p5
    return np.concatenate([P[:, 9:10], p5, qq, np.prod(1 - qq, 1, keepdims=True)], 1).astype(np.float32)


def aux_make_model(a, L):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModel, BitsAndBytesConfig
    torch.zeros(1, device="cuda")   # 주 스레드에서 CUDA 컨텍스트 먼저(fGPU)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    base = AutoModel.from_pretrained(str(a.model), quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)   # 원본 True → 끔(수학적 동일)
    lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    net = get_peft_model(base, lora)
    head = torch.nn.Linear(base.config.hidden_size, 46).cuda()
    torch.nn.init.zeros_(head.bias)
    torch.nn.init.normal_(head.weight, std=0.01)
    L.info(f"학습 파라미터 LoRA {sum(p.numel() for p in net.parameters() if p.requires_grad):,} + 헤드 "
           f"{sum(p.numel() for p in head.parameters()):,} | hidden {base.config.hidden_size} | {gpu_mem()}")
    return net, head


def aux_make_predict(net, head):
    import torch

    def forward(it):
        h = net(input_ids=torch.tensor([it["ids"]], device="cuda")).last_hidden_state[0]
        return head(h[torch.tensor(it["ends"], device="cuda")].float())

    @torch.no_grad()
    def predict(items):
        net.eval()
        out = [torch.sigmoid(forward(it)).cpu().numpy() for it in items]
        net.train()
        return np.concatenate(out)

    return forward, predict


def aux_write_epoch(L, od, sets, predict, ep, meta):
    """dev·valid: 증상 확률(팀 공통 형식) + aux 20열. dev만 지표 기록."""
    od.mkdir(parents=True, exist_ok=True)
    for name, (files, n_utt, gold, items) in sets:
        tp = time.time()
        P = predict(items)
        A = aux20(P, np.concatenate([it["said"] for it in items]))
        np.savez(od / f"aux_{name}.npz", aux=A, label_files=np.array(files), n_utt=n_utt)
        save_probs(od / f"{name}.npz", files, n_utt, P[:, :9], {**meta, "epoch": ep})
        msg = f"[predict ep{ep}] {name}: 통화 {len(files)} 시점 {int(n_utt.sum())} | aux 열 평균 rem {A[:, 0].mean():.3f} s {A[:, 19].mean():.3f} | {fmt_dur(time.time() - tp)}"
        if name == "dev":
            top = (P[:, :9] >= 0.5).copy()
            e = ~top.any(1)
            top[np.where(e)[0], P[e, :9].argmax(1)] = True
            t1 = float(per_call_41(n_utt, gold, top).mean())
            st = float(per_call_41(n_utt, gold, P[:, :9] >= 0.5).mean())
            msg += f" | 4-1 top1 {t1:.4f} | 엄격 p≥.5 {st:.4f}"
            L.event("dev_metrics", epoch=ep, top1_41=t1, strict_41=st, aux_col_mean=dict(zip(AUX_COLS, A.mean(0).round(4).tolist())))
        L.info(msg)


def aux_run_train(a):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)   # 원본과 같은 시점(토크나이저 적재 전)
    L = RunLog(a.run_dir, "train", a)
    try:
        tok = AutoTokenizer.from_pretrained(str(a.model))
        fit_ids = {x.strip() for x in open(a.train_ids) if x.strip()}
        dev_ids = {x.strip() for x in open(a.eval_ids) if x.strip()}
        assert not fit_ids & dev_ids
        _, _, _, fit = aux_build(a.data_root / "train/label", fit_ids, tok, a.maxlen)
        dev = aux_build(a.data_root / "train/label", dev_ids, tok, a.maxlen, targets=False)
        val = aux_build(a.data_root / "valid/label", None, tok, a.maxlen, targets=False)
        if a.smoke:
            fit = fit[:a.smoke]
        rem_rate = np.concatenate([it["rem"] for it in fit]).mean()
        risk_rate = np.concatenate([it["hz"][2] for it in fit]).mean()
        ev_rate = np.concatenate([it["hz"][1] for it in fit]).sum() / max(1, np.concatenate([it["hz"][2] for it in fit]).sum())
        L.info(f"fit {len(fit)} / dev {len(dev[3])} / valid {len(val[3])} | {a.maxlen}토큰 넘는 fit 통화 "
               f"{sum(it['ends'][-1] == a.maxlen - 1 for it in fit)} | 목표: rem 양성 {rem_rate:.3f}, 위험 집합 비율 {risk_rate:.3f}, "
               f"위험 집합 중 사건 비율 {ev_rate:.3f}")
        manifest = Path(a.model).parent / "_MANIFEST.json"
        L.write_json("inputs.json", {"model": str(a.model), "model_manifest": (json.loads(manifest.read_text()).get(Path(a.model).name, {})
                                                                               .get("revision_resolved") if manifest.is_file() else None),
                                     "train_ids_sha256": sha256(a.train_ids), "eval_ids_sha256": sha256(a.eval_ids),
                                     "n": {"fit": len(fit), "dev": len(dev[3]), "valid": len(val[3])}})
        net, head = aux_make_model(a, L)
        forward, predict = aux_make_predict(net, head)
        pi = np.stack([it["y"] for it in fit]).mean(0)
        pw = torch.tensor(((1 - pi) / pi) ** a.pos_weight, dtype=torch.float32, device="cuda")
        L.info(f"pos_weight {dict(zip(SYMPTOMS, pw.cpu().numpy().round(4).tolist()))} | 손실 무게 bce {a.bce_w} jacc {a.jacc_w} rem {a.rem_w} haz {a.haz_w}")
        opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.requires_grad], "lr": a.lr},
                                 {"params": head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
        steps = len(fit) * a.epochs // a.accum
        sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
        L.info(f"총 optimizer step {steps} | warmup {int(0.03 * steps)}")
        ls = torch.nn.functional.logsigmoid
        net.train()
        t0, run, ostep, seen = time.time(), 0.0, 0, 0
        win = dict(loss=0.0, bce=0.0, jac=0.0, rem=0.0, haz=0.0, n=0, tok=0)
        t_win, outs = time.time(), {}
        meta = dict(model=f"{a.model} NF4 + LoRA r{a.r}, 발화 끝 hidden → Linear(46), {a.maxlen}토큰, 스트리밍",
                    loss=f"bce {a.bce_w} jacc {a.jacc_w} rem {a.rem_w} haz {a.haz_w}", train="fit만", seed=a.seed)
        for ep in range(1, a.epochs + 1):
            order = list(range(len(fit)))
            random.shuffle(order)
            torch.cuda.reset_peak_memory_stats()
            ep_l = 0.0
            for k, i in enumerate(order):
                it = fit[i]
                z = forward(it)
                lg, zr, zh = z[:, :9], z[:, 9:10], z[:, 10:]
                y = torch.from_numpy(it["y"]).cuda()[None].expand_as(lg)
                l_bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)
                p = torch.sigmoid(lg)
                tp = (p * y).sum(-1)   # soft Jaccard = Σp·y / Σ(p + y − p·y)
                l_jac = (1 - tp / (tp + (p * (1 - y)).sum(-1) + ((1 - p) * y).sum(-1)).clamp_min(1e-6)).mean()
                l_rem = torch.nn.functional.binary_cross_entropy_with_logits(zr[:, 0], torch.from_numpy(it["rem"]).cuda())
                ns, ev, rk = (torch.from_numpy(it["hz"][j]).cuda() for j in range(3))
                zz = zh.view(-1, 9, 4)
                ar = torch.arange(4, device=zz.device)
                l_haz = (((ar < ns[..., None]) * -ls(-zz) + (ar == ns[..., None]) * ev[..., None] * -ls(zz)).sum(-1) * rk).sum(1) / 9
                l_haz = l_haz.mean()
                loss = a.bce_w * l_bce
                loss = loss + a.jacc_w * l_jac
                loss = loss + a.rem_w * l_rem
                loss = loss + a.haz_w * l_haz
                (loss / a.accum).backward()
                lv = loss.item()
                run += lv
                ep_l += lv
                seen += 1
                for key, v in (("loss", lv), ("bce", l_bce.item()), ("jac", l_jac.item()), ("rem", l_rem.item()), ("haz", l_haz.item())):
                    win[key] += v
                win["n"] += 1
                win["tok"] += len(it["ids"])
                if (k + 1) % a.accum == 0:
                    gn = torch.nn.utils.clip_grad_norm_([p_ for p_ in net.parameters() if p_.requires_grad] + list(head.parameters()), 1.0)
                    opt.step()
                    sch.step()
                    opt.zero_grad()
                    ostep += 1
                    L.event("step", step=ostep, epoch=ep, calls=k + 1, grad_norm=float(gn), lr_lora=opt.param_groups[0]["lr"],
                            lr_head=opt.param_groups[1]["lr"])
                if (k + 1) % a.log_every == 0:
                    dt, n = time.time() - t_win, win["n"]
                    L.info(f"[train] ep{ep} {k + 1}/{len(fit)} | loss {win['loss'] / n:.4f} (bce {win['bce'] / n:.4f} jacc {win['jac'] / n:.4f} "
                           f"rem {win['rem'] / n:.4f} haz {win['haz'] / n:.4f}) | step {ostep}/{steps} | lr {opt.param_groups[0]['lr']:.3e} | "
                           f"{n / dt:.2f} 통화/s | {win['tok'] / dt:,.0f} tok/s | ETA(학습) {fmt_dur((time.time() - t0) / seen * (len(fit) * a.epochs - seen))} | {gpu_mem()}")
                    L.event("window", epoch=ep, calls=k + 1, **{key: win[key] / n for key in ("loss", "bce", "jac", "rem", "haz")},
                            calls_per_s=n / dt, **gpu_mem())
                    win = dict(loss=0.0, bce=0.0, jac=0.0, rem=0.0, haz=0.0, n=0, tok=0)
                    t_win = time.time()
                if (k + 1) % 400 == 0:   # 원본과 같은 줄
                    el = time.time() - t0
                    L.info(f"[orig] ep{ep} {k + 1}/{len(fit)} loss {run / 400:.4f} {el:.0f}s "
                           f"(에폭당 예상 {el / ((ep - 1) * len(fit) + k + 1) * len(fit) / 3600:.1f}h)")
                    run = 0.0
                if a.max_calls and ep == 1 and k + 1 >= a.max_calls:
                    L.info(f"--max-calls {a.max_calls} 도달 → 진단 종료")
                    L.close(status="diagnostic_stop")
                    return
            L.info(f"[train] epoch {ep} 끝 | 평균 손실 {ep_l / len(fit):.4f} | {gpu_mem()}")
            if ep == 1 and a.check_stream:
                worst = 0.0
                with torch.no_grad():
                    net.eval()
                    for it in dev[3][:a.check_stream]:
                        full = torch.sigmoid(forward(it))
                        t = len(it["ends"]) // 2
                        pre = dict(ids=it["ids"][:it["ends"][t] + 1], ends=it["ends"][:t + 1])
                        worst = max(worst, (torch.sigmoid(forward(pre)) - full[:t + 1]).abs().max().item())
                    net.train()
                L.info(f"[check_stream] dev 통화 {a.check_stream}개, 접두 vs 전체 최대 확률 차 {worst:.2e} (팀 8B 기록 5.8e-3 수준이면 정상)")
                L.event("check_stream", max_diff=worst)
            od = a.run_dir / f"ep{ep}"
            aux_write_epoch(L, od, (("dev", dev), ("valid", val)), predict, ep, meta)
            ck = a.run_dir / f"lora_ep{ep}"
            net.save_pretrained(ck)
            torch.save(head.state_dict(), ck / "head.pt")
            L.info(f"[save] epoch {ep} → {od}, {ck} | 경과 {fmt_dur(time.time() - t0)}")
            outs.update({f"aux_dev_ep{ep}": od / "aux_dev.npz", f"aux_valid_ep{ep}": od / "aux_valid.npz",
                         f"adapter_ep{ep}": ck / "adapter_model.safetensors", f"head_ep{ep}": ck / "head.pt"})
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


def aux_run_avg(a):
    """원본 m4_avg_aux.py와 같음: 같은 통화·순서 확인 후 float64 균등 평균."""
    L = RunLog(a.run_dir, "avg", a, env=False)
    outs = {}
    for s in ("dev", "valid"):
        D = [np.load(Path(p) / f"aux_{s}.npz") for p in a.inputs]
        for d in D[1:]:
            assert list(d["label_files"]) == list(D[0]["label_files"]) and np.array_equal(d["n_utt"], D[0]["n_utt"])
        out = a.run_dir / f"aux_{s}.npz"
        np.savez_compressed(out, aux=np.mean([d["aux"].astype(np.float64) for d in D], 0), label_files=D[0]["label_files"], n_utt=D[0]["n_utt"])
        outs[s] = out
        L.info(f"{s}: {len(D)}개 평균 → {out}")
    L.close(outs)




# =========================================================================== 결합 (front_mix.py)
def mix_eval_set(F, M, split, data_root: Path, eval_ids: Path):
    """평가 대상(통화 목록·발화 수·정답). dev = splits/dev.txt, val = valid 전체."""
    if split == "dev":
        ids = {x.strip() for x in Path(eval_ids).read_text().split() if x.strip()}
        files, n, g = F.load_targets(str(Path(data_root) / "train/label"), ids)
    else:
        files, n, g = F.load_targets(str(Path(data_root) / "valid/label"), None)
    return M.EvalSet(files, n, g)


def mix_load_members(F, members, split, S):
    """구성원 확률을 읽고 평가 대상과 순서·길이를 대조한다."""
    out = []
    for name, d in members:
        p = F.load_probs(str(Path(d) / f"{split}.npz"))
        F.check_probs(p, S.label_files, S.n_utt, f"{name}/{split}")
        out.append(p["probs"].astype(np.float64))
    return out


def mix_dev_metrics(M, S, p):
    """규정 준수(p ≥ .5) 판정으로 통화 끝 Macro-F1과 규칙 정지(t ≥ 5, max p ≥ .8) 4-2 점수."""
    last = S.offsets[1:] - 1
    mf1 = M.macro_f1(S.gold, p[last] >= 0.5)
    h = M.halt_conf(S, p)
    P = p[S.offsets[:-1] + h - 1] >= 0.5
    E = M.earliness(h, S.n_utt)
    return mf1, float(M.pooled_42(np.ones((1, len(E))), S.gold, P, E)[0]), float(E.mean()), float(h.mean())


def run_mix(a):
    """정한 무게로 <run-dir>/{dev,val}.npz (확률 가중 평균, logit 평균 아님)."""
    F, M = ledger_tools()
    members = []
    for x in a.member:
        name, _, d = x.partition("=")
        if not d:
            raise SystemExit(f"--member 형식은 이름=폴더: {x}")
        members.append((name, d))
    names = [n for n, _ in members]
    L = RunLog(a.run_dir, f"mix-{a.stage}", a, env=False)
    try:
        w = [float(x) for x in a.weights.split(",")]
        if len(w) != len(members) or abs(sum(w) - 1) > 1e-6:
            raise SystemExit(f"무게 개수·합 확인: {w}")
        outs = {}
        for split in ("dev", "val"):
            S = mix_eval_set(F, M, split, a.data_root, a.eval_ids)
            p = sum(wi * pp for wi, pp in zip(w, mix_load_members(F, members, split, S), strict=True))
            meta = {"members": dict(members), "weights": dict(zip(names, w, strict=True)),
                    "combine": "probability weighted mean", "selected_on": "dev"}
            F.save_probs(str(a.run_dir / f"{split}.npz"), S.label_files, S.n_utt, p, meta)
            outs[split] = a.run_dir / f"{split}.npz"
            if split == "dev":
                mf1, s42, e, h = mix_dev_metrics(M, S, p)
                L.info(f"dev: 통화 끝 mF1 {mf1:.4f} | 규칙 정지(.8) 4-2 {s42:.4f} (평균 정지 {h:.2f})")
        (a.run_dir / "mix.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


# =========================================================================== 정지 분류기 (팀 m4_lhalt 병렬판)
# 채택 설정: CLS=1 CLSW=1 THETAS=0 P05=1 BAG=6 ITERS=3 MSL=300, 변형 lhalt. 학습 로직은 원본 그대로.
# 정답·통화 길이는 학습 목표(선형화한 4-2 이득)를 만들 때만 쓰고, 특징은 그 시점까지의 확률·t·AUX뿐이다.
HALT_FOLDS = 5


def halt_load(F, M, split, probs_dir, a):
    """장부 분할 순서의 정답·발화 수 + 확률(대조 포함)."""
    ids = set(open(a.eval_ids).read().split()) if split == "dev" else None
    files, n, g = F.load_targets(str(a.data_root / ("train/label" if split == "dev" else "valid/label")), ids)
    pdir = Path(probs_dir)
    path = pdir / "dev.npz" if split == "dev" else next(pdir / x for x in ("val.npz", "valid.npz") if (pdir / x).exists())
    d = F.load_probs(str(path))
    F.check_probs(d, files, n, str(pdir))
    return M.EvalSet(files, n, g), d["probs"].astype(np.float64)


def halt_load_aux(split, S, pats: str):
    """'@'를 dev/valid로 바꿔 읽은 보조 열을 이어붙임(장부 순서 확인)."""
    cols = []
    for pat in pats.split(","):
        d = np.load(pat.replace("@", split))
        assert list(d["label_files"]) == list(S.label_files), pat
        assert np.array_equal(d["n_utt"], S.n_utt), pat
        k = [k for k in d.files if k not in ("label_files", "n_utt")][0]
        x = d[k].astype(np.float64)
        cols.append(x[:, None] if x.ndim == 1 else x)
    return np.concatenate(cols, 1)


def halt_features(S, p, aux, M):
    """특징 99열: 판정 확률 9 | 1위·2위 확률, ≥.5 개수, 최소|p−.5|, t, log t | 판정 유지 길이, 직전·3시점 전 대비 최대 변화,
    통화 안 누적 최대 | AUX 20 × (값, 누적 최소, 누적 최대, 직전 대비 변화). 모두 그 시점까지의 정보."""
    first = S.offsets[:-1][S.call]

    def prev(k):
        return p[np.maximum(np.arange(len(p)) - k, first)]   # 통화 시작 전이면 첫 시점

    top = M.dec_top1(p)
    same = (top == M.dec_top1(prev(1))).all(1) & (S.t > 1)
    run = np.zeros(len(p))   # 예측 세트가 몇 순간째 그대로인지
    for j in range(1, len(p)):
        run[j] = run[j - 1] + 1 if same[j] else 0
    ps = np.sort(p, 1)
    cmax = pd.Series(p.max(1)).groupby(S.call).cummax().values
    extra = []
    if aux is not None:
        g = pd.DataFrame(aux).groupby(S.call)
        extra += [aux, g.cummin().values, g.cummax().values, aux - aux[np.maximum(np.arange(len(aux)) - 1, first)]]
    base = [p, ps[:, -1], ps[:, -2], (p >= 0.5).sum(1), np.abs(p - 0.5).min(1), S.t, np.log(S.t)]
    base += [run, np.abs(p - prev(1)).max(1), np.abs(p - prev(3)).max(1), cmax]
    return np.column_stack(base + extra)


def halt_lin_point(S, M, top, h, rows):
    """정책 h로 멈췄을 때 클래스별 TP/FP/FN·F1·E (선형화 지점)."""
    P, G = top[S.offsets[:-1] + h - 1][rows], S.gold[rows]
    tp, fp, fn = (G & P).sum(0), (~G & P).sum(0), (G & ~P).sum(0)
    D = np.maximum(2 * tp + fp + fn, 1)
    keep = (tp + fp + fn) > 0
    fbar = (2 * tp / D)[keep].mean()
    ebar = M.earliness(h, S.n_utt)[rows].mean()
    d_tp, d_err = 2 * (fp + fn) / D**2, -2 * tp / D**2
    return fbar, ebar, d_tp * keep / keep.sum(), d_err * keep / keep.sum()


def halt_utility(S, M, top, lp, rows_n, q):
    """정답 대신 Platt 보정 확률 q로 본 F1 미분 기댓값 + 조기판단력 몫."""
    fbar, ebar, a_, b_ = lp
    g = (top * q) @ a_ + (top * (1 - q) + ~top * q) @ b_
    e = M.earliness(S.t, S.n_utt[S.call])
    return ebar * g + fbar * e / rows_n


def halt_first_stop(S, stop):
    """stop이 참인 첫 시점(t ≥ 5, 없으면 N)과 행별 '다음 정지 행'."""
    ok = stop & (S.t >= 5)
    last = S.offsets[1:][S.call] - 1
    nxt = np.empty(len(ok), int)
    cur = None
    for j in range(len(ok) - 1, -1, -1):
        if j == last[j]:
            cur = j
        nxt[j] = cur
        if ok[j]:
            cur = j
    h = np.array([np.flatnonzero(ok[s:e])[0] + 1 if ok[s:e].any() else e - s
                  for s, e in zip(S.offsets[:-1], S.offsets[1:], strict=True)])
    return h, nxt


def halt_fit_policy(S, M, X, calls, p, omp, cfg):
    """calls(통화 번호)로 정책 반복 학습. 목표 = 지금 멈춘 효용 − 현재 정책대로 계속한 효용.
    첫 정책은 확신도 규칙(max p ≥ .8). BAG개 HGB(통화 복원추출 무게, |이득| 무게)를 스레드로 동시에. 반환: HGB 목록."""
    from concurrent.futures import ThreadPoolExecutor

    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    rows = np.isin(S.call, calls)
    cm = np.isin(np.arange(len(S.n_utt)), calls)
    W = M.fit_platt(p[rows], S.t[rows], S.gold_rows[rows])
    q = M.apply_platt(p, S.t, W)
    top = p >= 0.5   # 판정 p ≥ .5, 채움 없음
    stop = p.max(1) >= 0.8
    ms = []
    for it in range(cfg["iters"]):
        h, nxt = halt_first_stop(S, stop)
        lp = halt_lin_point(S, M, top, h, cm)
        u = halt_utility(S, M, top, lp, len(calls), q)
        y = (u - u[nxt]) * len(calls)   # 지금 멈춤 − 정책대로 계속
        tr = rows & (S.t >= 5) & (nxt != np.arange(len(u)))   # 마지막 시점 제외

        def one(k, it=it, y=y, tr=tr):
            w = np.zeros(len(S.n_utt))
            w[calls] = np.random.default_rng(100 * it + k).multinomial(len(calls), np.full(len(calls), 1 / len(calls)))
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=cfg["msl"], random_state=k)
            with threadpool_limits(omp):
                return m.fit(X[tr], y[tr] > 0, sample_weight=np.abs(y[tr]) * w[S.call][tr])

        with ThreadPoolExecutor(cfg["bag"]) as ex:
            ms = list(ex.map(one, range(cfg["bag"])))
        stop = halt_score(ms, X) >= 0.0
    return ms


def halt_score(models, X):
    """정지 점수 = 평균 P(지금 멈춤이 이득) − .5. 0 이상(= P ≥ .5)이면 멈춤."""
    return np.mean([m.predict_proba(X)[:, 1] - 0.5 for m in models], 0)


def _halt_job(args):
    """프로세스 작업 하나: 학습 통화로 정책을 학습하고 대상 행의 정지 점수와 모델을 돌려준다."""
    S, X, p, calls, Xt, omp, cfg = args
    _, M = ledger_tools()
    ms = halt_fit_policy(S, M, X, calls, p, omp, cfg)
    return halt_score(ms, Xt), ms


def halt_decide(S, M, p, score):
    """정지 시점 h(t ≥ 5에서 점수 ≥ 0인 첫 시점, 없으면 끝)와 그때의 판정 p ≥ .5, 조기판단력."""
    h = halt_first_stop(S, score >= 0.0)[0]
    P = (p >= 0.5)[S.offsets[:-1] + h - 1]
    return h, P, M.earliness(h, S.n_utt)


def check_aux(pattern):
    """AUX 출력 aux_{dev,valid}.npz가 실제로 있는지 확인(없으면 학습 전에 오류)."""
    if not pattern:
        raise SystemExit("AUX 출력 경로가 없습니다: config.env의 DCC_AUX(예: /경로/aux_@.npz)를 지정하세요.")
    missing = [pt.replace("@", s) for pt in pattern.split(",") for s in ("dev", "valid") if not Path(pt.replace("@", s)).is_file()]
    if missing:
        raise SystemExit(f"AUX 출력 파일이 없습니다: {missing} (DCC_AUX 확인, 또는 --no-aux 없이 실행해 AUX를 학습)")


def run_halt(a):
    """train : dev 전체로 최종 정지 모델 학습 → halt_model.joblib + Validation 판정·정지 CSV
       eval  : 위 + dev 5-fold OOF 4-2(선택 지표)"""
    check_aux(a.auxl)
    import joblib
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    F, M = ledger_tools()
    cfg = {"bag": a.bag, "iters": a.iters, "msl": a.msl}
    L = RunLog(a.run_dir, f"halt-{a.stage}", a)
    try:
        t0 = time.time()
        Sv, pv = halt_load(F, M, "valid", a.probs, a)
        aux_v = halt_load_aux("valid", Sv, a.auxl) if a.auxl else None
        Xv = halt_features(Sv, pv, aux_v, M)
        outs = {}
        Sd, pd_ = halt_load(F, M, "dev", a.probs, a)
        aux_d = halt_load_aux("dev", Sd, a.auxl) if a.auxl else None
        Xd = halt_features(Sd, pd_, aux_d, M)
        nd = len(Sd.n_utt)
        L.info(f"dev 통화 {nd} 시점 {len(pd_):,} | Validation 통화 {len(Sv.n_utt)} 시점 {len(pv):,} | 특징 {Xd.shape[1]}열 | 설정 {cfg}")
        L.write_json("inputs.json", {"probs": str(a.probs), "auxl": a.auxl, "eval_ids_sha256": sha256(a.eval_ids),
                                     "probs_sha256": {f.name: sha256(f) for f in sorted(Path(a.probs).glob("*.npz"))},
                                     "n_features": int(Xd.shape[1])})
        fold = np.random.default_rng(0).permutation(nd) % HALT_FOLDS   # 원본과 같은 fold
        jobs = [] if a.stage == "train" else [(Sd, Xd, pd_, np.flatnonzero(fold != f), Xd[fold[Sd.call] == f]) for f in range(HALT_FOLDS)]
        jobs.append((Sd, Xd, pd_, np.arange(nd), Xv))   # dev 전체 → Validation (= 제출 모델)
        omp = max(1, (os.cpu_count() or 1) // (len(jobs) * cfg["bag"]))
        L.info(f"작업 {len(jobs)}개(프로세스) × BAG {cfg['bag']}(스레드), HGB 스레드 {omp}")
        with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as ex:
            res = list(ex.map(_halt_job, [(*j, omp, cfg) for j in jobs]))
        sv_score, models = res[-1]
        if a.stage == "eval":
            pred = np.zeros(len(pd_))
            for f in range(HALT_FOLDS):
                pred[fold[Sd.call] == f] = res[f][0]
            hd, Pd, Ed = halt_decide(Sd, M, pd_, pred)
            sd = float(M.pooled_42(np.ones((1, nd)), Sd.gold, Pd, Ed)[0])
            L.info(f"dev OOF 4-2 {sd:.4f} | F1 {M.macro_f1(Sd.gold, Pd):.4f} | E {Ed.mean():.4f} | 평균 정지 {hd.mean():.2f}")
            L.event("dev_oof", score_42=sd, f1=M.macro_f1(Sd.gold, Pd), E=Ed.mean(), halt=hd.mean())
            np.savez_compressed(a.run_dir / "dev_oof_scores.npz", dev_oof=pred, dev_halt=hd)
            outs["dev_oof_scores"] = a.run_dir / "dev_oof_scores.npz"
        bundle = {"format": "dcc_m4_halt_v1", "models": models, "n_features": int(Xd.shape[1]), "config": cfg,
                  "decision": "score = mean_k(P_k(stop) − .5); 첫 t ≥ 5에서 score ≥ 0이면 멈춤, 끝까지 없으면 마지막 발화",
                  "features": "halt_features(S, p, aux): 판정 확률 9 + 요약 10 + AUX 20 × 4 (이 파일)",
                  "front": str(a.probs), "auxl": a.auxl, "trained_on": f"dev {nd}통화 (fit 학습 모델들의 dev 확률)",
                  "created": datetime.now(KST).isoformat(timespec="seconds")}
        joblib.dump(bundle, a.run_dir / "halt_model.joblib", compress=3)
        outs["halt_model"] = a.run_dir / "halt_model.joblib"
        L.info(f"[save] 최종 정지 모델 → {outs['halt_model']} (HGB {len(models)}개)")
        hv, Pv, Ev = halt_decide(Sv, M, pv, sv_score)
        sv = float(M.pooled_42(np.ones((1, len(Ev))), Sv.gold, Pv, Ev)[0])
        msg = f"Validation 4-2 {sv:.4f} | F1 {M.macro_f1(Sv.gold, Pv):.4f} | E {Ev.mean():.4f} | 평균 정지 {hv.mean():.2f}"
        L.info(msg + f" | {fmt_dur(time.time() - t0)}")
        L.event("val", score_42=sv, f1=M.macro_f1(Sv.gold, Pv), E=Ev.mean(), halt=hv.mean())
        pd.DataFrame({"label_file": Sv.label_files, "halt_step": hv,
                      "symptom": [";".join(np.array(F.SYMPTOMS)[r]) for r in Pv]}).to_csv(a.run_dir / "val_pred.csv", index=False)
        np.savez_compressed(a.run_dir / "val_scores.npz", val=sv_score, val_halt=hv)
        outs.update(val_pred=a.run_dir / "val_pred.csv", val_scores=a.run_dir / "val_scores.npz")
        L.close(outs)
    except BaseException:
        L.info("오류\n" + traceback.format_exc())
        L.close(status="failed")
        raise


# =========================================================================== CLI
F1_TAPT = dict(max_length=512, batch_size=8, grad_accum=2, eval_batch_size=8, epochs=2, lr=5e-5,
               weight_decay=0.01, mlm_probability=0.15, seed=42)
F1_FULL = dict(max_length=512, batch_size=16, epochs=3, lr=2e-5, warmup=0.06, weight_decay=0.01, sam_rho=0.05, k_prefix=2, seed=0)
F1_PREFIX = dict(F1_FULL, epochs=1, lr=1e-5)


def derive(a, **kw):
    b = argparse.Namespace(**vars(a))
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def cmd_f1(a):
    need_cuda()
    a.forbid_ids = a.eval_ids
    if a.stage == "tapt":
        return run_tapt(derive(a, **F1_TAPT))
    if a.stage == "full":
        return run_hx(derive(a, **F1_FULL, init_ckpt=None), "full")
    if a.stage == "prefix":
        return run_hx(derive(a, **F1_PREFIX, model_dir=None), "prefix")
    if a.stage == "export":
        return f1_run_export(a)
    o = a.out_dir
    adapted = run_tapt(derive(a, **F1_TAPT, run_dir=o / "1_tapt"))
    full = run_hx(derive(a, **F1_FULL, model_dir=adapted, init_ckpt=None, run_dir=o / "2_full"), "full")
    final = run_hx(derive(a, **F1_PREFIX, model_dir=None, init_ckpt=full, run_dir=o / "3_prefix"), "prefix")
    f1_run_export(derive(a, ckpt=final, run_dir=o / "4_export"))
    return o


def cmd_f2(a):
    need_cuda()
    if a.stage == "train":
        return f2_run_train(a)
    if a.stage == "export":
        return f2_run_export(a)
    o = a.out_dir
    f2_run_train(derive(a, run_dir=o / "train"))
    f2_run_export(derive(a, ckpt=o / "train" / f"seed{a.seed}.pt", run_dir=o / "export"))
    return o


def cmd_aux(a):
    if a.stage == "train":
        need_cuda()
    return {"train": aux_run_train, "avg": aux_run_avg}[a.stage](a)


def cmd_all(a):
    """전체 재학습: F1 → F2(F1 TAPT 인코더 공유) → F3b → [AUX seed 0·1 → 평균] → 결합 .5/.2/.3 → 정지 eval(OOF·Val·모델 저장).
    기본: AUX(Qwen3-8B 생존분석 LoRA) seed 0·1 학습 → ep2 평균을 정지 분류기 입력으로.
    --no-aux: AUX를 학습하지 않고 DCC_AUX의 기존 출력 aux_{dev,valid}.npz를 쓴다(파일이 없으면 시작 전에 오류)."""
    if a.no_aux:
        check_aux(AUX_PATTERN)   # 몇 시간 학습 뒤가 아니라 시작 전에 확인
    elif not (Path(a.qwen8b) / "config.json").is_file():
        raise SystemExit(f"AUX 학습용 Qwen3-8B-Base가 없습니다: {a.qwen8b} (download_models.py 기본 실행으로 받기)")
    need_cuda()
    R = a.out_dir
    com = dict(data_root=a.data_root, train_ids=a.train_ids, eval_ids=a.eval_ids, overwrite=a.overwrite, log_root=R)
    ns = argparse.Namespace
    cmd_f1(ns(stage="all", model_dir=a.klue, out_dir=R / "f1", max_steps=0, stop_after=0, log_every=50,
              init_ckpt=None, ckpt=None, run_dir=None, **com))
    f2 = dict(PARSER_DEFAULTS["f2"], model=R / "f1/1_tapt/adapted_model", out_dir=R / "f2", stage="all", **com)
    cmd_f2(ns(**f2))
    f3_run(ns(**dict(PARSER_DEFAULTS["f3"], model=a.qwen17, run_dir=R / "f3b", **com)))
    auxl = AUX_PATTERN
    if not a.no_aux:
        for s in (0, 1):
            aux_run_train(ns(**dict(PARSER_DEFAULTS["aux"], stage="train", model=a.qwen8b, seed=s, run_dir=R / f"aux/s{s}", **com)))
        aux_run_avg(ns(stage="avg", inputs=[R / "aux/s0/ep2", R / "aux/s1/ep2"], run_dir=R / "aux/avg", **com))
        auxl = str(R / "aux/avg/aux_@.npz")
    run_mix(ns(stage="write", member=[f"F1={R}/f1/4_export", f"F2={R}/f2/export", f"F3={R}/f3b"], weights="0.5,0.2,0.3",
               run_dir=R / "mix", **com))
    run_halt(ns(stage="eval", probs=R / "mix", auxl=auxl, bag=6, iters=3, msl=300, run_dir=R / "halt", **com))


PARSER_DEFAULTS: dict = {}


def build_parser():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = P.add_subparsers(dest="cmd", required=True)

    def common(p, run_dir_required=False):
        p.add_argument("--run-dir", type=Path, required=run_dir_required, help="단계 출력 폴더")
        p.add_argument("--log-root", type=Path, help="pipeline.log·runs.jsonl 위치 (기본: run-dir의 부모)")
        p.add_argument("--data-root", type=Path, default=DATA_ROOT)
        p.add_argument("--train-ids", type=Path, default=FIT_IDS)
        p.add_argument("--eval-ids", type=Path, default=DEV_IDS)
        p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("f1", help="F1 KLUE M3-2")
    p.add_argument("stage", choices=["tapt", "full", "prefix", "export", "all"])
    common(p)
    p.add_argument("--model-dir", type=Path, help="tapt/full 출발 HF 폴더 (all: 원본 klue/roberta-large)")
    p.add_argument("--init-ckpt", type=Path, help="prefix 출발 (full의 final.pt)")
    p.add_argument("--ckpt", type=Path, help="export 대상 (prefix의 final.pt)")
    p.add_argument("--out-dir", type=Path, help="all: 1_tapt,2_full,3_prefix,4_export 상위 폴더")
    p.add_argument("--max-steps", type=int, default=0, help="총 step 상한(스케줄도 이 값 기준)")
    p.add_argument("--stop-after", type=int, default=0, help="진단: 스케줄은 그대로, N step 뒤 멈춤(원본 로그 대조)")
    p.add_argument("--log-every", type=int, default=50)
    p.set_defaults(func=cmd_f1)

    p = sub.add_parser("f2", help="F2 블록 인과 LAAT")
    p.add_argument("stage", choices=["train", "export", "all"])
    common(p)
    p.add_argument("--model", type=Path, help="train: 인코더 출발점(F1 TAPT adapted_model)")
    p.add_argument("--ckpt", type=Path, help="export: train의 seed0.pt")
    p.add_argument("--out-dir", type=Path, help="all: train, export 상위 폴더")
    p.add_argument("--maxlen", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--head-lr-mult", type=float, default=10.0)
    p.add_argument("--att-dim", type=int, default=512)
    p.add_argument("--pos-weight", type=float, default=0.5)
    p.add_argument("--sam-rho", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--select", default="jacc_top1", choices=["jacc_top1", "jacc_p05"])
    p.add_argument("--check-stream", type=int, default=30)
    p.add_argument("--smoke", type=int, default=0, help="진단: fold마다 앞 N통화")
    p.add_argument("--stop-after-it", type=int, default=0, help="진단: epoch1의 반복 N(200 배수) 로그 뒤 멈춤")
    p.set_defaults(func=cmd_f2)
    PARSER_DEFAULTS["f2"] = {a_.dest: a_.default for a_ in p._actions if a_.dest not in ("help", "stage", "model", "out_dir") and a_.dest not in
                             ("run_dir", "log_root", "data_root", "train_ids", "eval_ids", "overwrite")}

    p = sub.add_parser("f3", help="F3b Qwen3-1.7B 스트리밍 (F3a: --prompt '' --sep ' ')")
    common(p, run_dir_required=False)
    p.add_argument("--model", type=Path, help="Qwen3-1.7B-Base 로컬 폴더")
    p.add_argument("--prompt", default=F3_PROMPT, help='F3a는 ""')
    p.add_argument("--sep", default="\n", help='발화 앞 구분자. F3a는 " "')
    p.add_argument("--maxlen", type=int, default=1024, help="통화 토큰 한도(지시문 별도)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--use-epoch", type=int, default=2, help="최종 {dev,val}.npz로 복사할 epoch(레시피 고정 2)")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--pos-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-stream", type=int, default=5)
    p.add_argument("--log-every", type=int, default=100, help="통화 단위 로그 간격(원본 400통화 줄도 함께)")
    p.add_argument("--smoke", type=int, default=0, help="진단: fit 앞 N통화만 학습")
    p.add_argument("--max-calls", type=int, default=0, help="진단: epoch1에서 N통화 학습 후 종료(재현 대조)")
    p.set_defaults(func=lambda a: f3_run(a))
    PARSER_DEFAULTS["f3"] = {a_.dest: a_.default for a_ in p._actions if a_.dest not in
                             ("help", "model", "run_dir", "log_root", "data_root", "train_ids", "eval_ids", "overwrite")}

    p = sub.add_parser("aux", help="AUX Qwen3-8B 생존분석 remhaz")
    p.add_argument("stage", choices=["train", "avg"])
    common(p)
    p.add_argument("--model", type=Path, help="Qwen3-8B-Base 로컬 폴더")
    p.add_argument("--inputs", nargs="+", help="avg: aux_{dev,valid}.npz가 있는 폴더들")
    p.add_argument("--maxlen", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--pos-weight", type=float, default=0.5)
    p.add_argument("--bce-w", type=float, default=0.3)
    p.add_argument("--jacc-w", type=float, default=1.0)
    p.add_argument("--rem-w", type=float, default=0.5)
    p.add_argument("--haz-w", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-stream", type=int, default=5)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--max-calls", type=int, default=0)
    p.set_defaults(func=cmd_aux)
    PARSER_DEFAULTS["aux"] = {a_.dest: a_.default for a_ in p._actions if a_.dest not in
                              ("help", "stage", "model", "seed", "run_dir", "log_root", "data_root", "train_ids", "eval_ids", "overwrite")}

    p = sub.add_parser("mix", help="앞단 확률 가중 평균")
    p.add_argument("stage", choices=["write"])
    common(p, run_dir_required=True)
    p.add_argument("--member", action="append", required=True, help="이름=폴더 (dev.npz, val.npz)")
    p.add_argument("--weights", default="0.5,0.2,0.3", help="쉼표 구분 무게(구성원 순서, 합 1)")
    p.set_defaults(func=run_mix)

    p = sub.add_parser("halt", help="정지 분류기")
    p.add_argument("stage", choices=["train", "eval"])
    common(p, run_dir_required=True)
    p.add_argument("--probs", type=Path, required=True, help="결합 확률 폴더 (dev.npz, val.npz)")
    p.add_argument("--auxl", default=AUX_PATTERN, help="AUX npz 경로(쉼표 여러 개), '@' = dev/valid. 기본 = config.env의 DCC_AUX")
    p.add_argument("--bag", type=int, default=6)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--msl", type=int, default=300)
    p.set_defaults(func=run_halt)

    p = sub.add_parser("all", help="전체 재학습 (F1→F2→F3b→[AUX×2→평균]→결합→정지)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--klue", type=Path, default=MODELS_ROOT / "klue__roberta-large")
    p.add_argument("--qwen17", type=Path, default=MODELS_ROOT / "Qwen__Qwen3-1.7B-Base")
    p.add_argument("--no-aux", action="store_true", help="AUX를 학습하지 않고 DCC_AUX의 기존 출력 사용(없으면 오류)")
    p.add_argument("--qwen8b", type=Path, default=MODELS_ROOT / "Qwen__Qwen3-8B-Base", help="AUX 학습용(--no-aux가 아닐 때)")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--train-ids", type=Path, default=FIT_IDS)
    p.add_argument("--eval-ids", type=Path, default=DEV_IDS)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_all)
    return P


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
