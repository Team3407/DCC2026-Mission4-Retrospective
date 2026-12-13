"""팀 공통 형식: 증상 순서, 평가 대상 로딩(템플릿 inference.py와 같은 규칙), 확률 파일 저장·읽기.

확률 파일(.npz) 규격 — 한 집합(dev 또는 Validation)의 모든 통화 × 모든 시점
  label_files : [C] str            평가 대상 json 파일명, 오름차순 (템플릿과 같은 순서)
  n_utt       : [C] int            통화별 발화조각 수 N
  probs       : [ΣN, 9] float16    통화 순서대로, 통화 안에서는 t = 1..N 순서. 열 순서는 SYMPTOMS
  meta        : str (JSON)         자유 기록 (모델, 체크포인트, 입력 규칙 등)
행 t의 확률은 앞 t개 발화조각만 보고 낸 값이어야 한다(인과성). 정답 배열은 넣지 않는다.
"""

from __future__ import annotations

import json
import os

import numpy as np

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]


def load_targets(label_dir: str, ids: set[str] | None = None):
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


def save_probs(path: str, label_files, n_utt, probs, meta: dict) -> None:
    """규격대로 저장한다. 확률은 float16으로 줄인다(팀의 모든 지표는 이 반올림 값으로 계산한다)."""
    probs = np.asarray(probs, dtype=np.float32)
    assert probs.shape == (int(np.sum(n_utt)), len(SYMPTOMS)), f"probs shape {probs.shape}"
    assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1, "확률은 [0, 1]의 유한값이어야 한다"
    np.savez_compressed(path, label_files=np.array(label_files), n_utt=np.asarray(n_utt, dtype=np.int32),
                        probs=probs.astype(np.float16), meta=json.dumps(meta, ensure_ascii=False))


def load_probs(path: str) -> dict:
    """규격 파일을 읽는다. 원본이 float32여도 float16으로 반올림한 값을 돌려준다(저장본과 같은 값)."""
    z = np.load(path, allow_pickle=False)
    missing = {"label_files", "n_utt", "probs"} - set(z.files)
    assert not missing, f"{path}: 키 없음 {missing}"
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return {"label_files": [str(x) for x in z["label_files"]], "n_utt": z["n_utt"].astype(np.int64),
            "probs": z["probs"].astype(np.float16).astype(np.float32), "meta": meta}


def check_probs(d: dict, label_files, n_utt, name: str) -> None:
    """확률 파일이 평가 대상과 정확히 같은 통화·같은 길이·같은 순서인지 확인한다."""
    assert d["label_files"] == list(label_files), f"{name}: 통화 목록/순서가 평가 대상과 다르다 " \
        f"({len(d['label_files'])} vs {len(label_files)})"
    assert np.array_equal(d["n_utt"], n_utt), f"{name}: 통화별 발화조각 수가 다르다"
    p = d["probs"]
    assert p.shape == (int(n_utt.sum()), len(SYMPTOMS)), f"{name}: probs shape {p.shape}"
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f"{name}: 확률이 [0, 1] 밖"
