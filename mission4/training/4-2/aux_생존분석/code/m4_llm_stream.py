"""미션4 스트리밍 LLM: Qwen3-8B-Base(4비트 NF4) + LoRA, 발화 끝 위치 hidden → Linear(9).

디코더(인과 어텐션)라 발화 t 끝 위치의 hidden은 그때까지의 발화만 본다 → 모든 순간을 forward 1번으로.
팀 E2(Qwen3-1.7B, LoRA r16, 1024토큰, 발화별 " "+text 이어붙임)와 같은 구조, 모델만 8B.
목적: 텍스트에 직접 안 나오는 증상(기저질환·상황에서 추론)을 큰 모델의 의학 지식으로 보완 → 앙상블 구성원.

데이터는 라벨 json에서 직접 읽고 발화는 (startAt, endAt) 순 — 팀 공통 형식과 같은 순서.
학습은 fit만, 에폭마다 dev·Validation 확률을 팀 공통 형식으로 저장 (outputs/m4/ledger/qwen8b-ep{e}/).
python scripts/m4_llm_stream.py [--smoke 200 --epochs 1]
"""
import argparse
import json
import os
import re
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(os.environ.get("DCC_AUX_ROOT", "dcc119"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B-Base")
ap.add_argument("--maxlen", type=int, default=1024)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--pos_weight", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--check_stream", type=int, default=5)
ap.add_argument("--tag", default="qwen8b")
ap.add_argument("--init_from", default="")    # 저장된 체크포인트 폴더(adapter_model.safetensors + head.pt)에서 이어 학습
ap.add_argument("--bce_w", type=float, default=1.0)
ap.add_argument("--jacc_w", type=float, default=0.0)   # 순간별 soft Jaccard 손실 무게 (공지 0.5 고정 대응)
ap.add_argument("--rem_w", type=float, default=0.0)   # 10번째 출력 '정답 증상 첫 단어 언급이 뒤에 남음' BCE 무게
ap.add_argument("--haz_w", type=float, default=0.0)   # 증상별 첫 언급까지 이산 위험률(Logistic-Hazard) 손실 무게, 출력 36개
ap.add_argument("--speaker", type=int, default=0)   # 1이면 발화 앞에 '요원:'/'신고자:' 화자 표시
ap.add_argument("--tv_beta_cls", default="")   # 예: "오심=1.6,구토=1.4,두통=1.4"
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
sys.path.insert(0, str(ROOT / "scripts/ledger_tools"))
from m4_format import SYMPTOMS, load_targets, save_probs  # noqa: E402
from m4_metrics import EvalSet, dec_top1, per_call_41  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)


# 4-2 정지 보조 출력 (팀 m4_llm_jacc.py --rem/--haz 정의 그대로, 사전 KW는 m4_learned_halt.py와 같음)
KW = {"고열": r"열이|열나|열 나|열도|고열|미열|체온|뜨거", "구토": r"토하|토를|토했|토해|구토|게우|오바이트", "두통": r"머리|두통",
      "복통": r"배가|배를|배 아|복통|명치|아랫배|윗배", "어지러움": r"어지|어질|빙빙", "열상": r"찢|베였|베인|피가|피 나|출혈|상처",
      "오심": r"메스|울렁|속이 안 좋|토할 것|미식|구역", "전신쇠약": r"기운|힘이 없|힘없|못 일어|축 처|처져|기력", "호흡곤란": r"숨|호흡|헉헉"}


def remain(us, y):
    """시점 t 뒤에 첫 단어 언급이 남은 정답 증상이 있나 (언급 없는 정답은 무시)."""
    f = [next((t for t, u in enumerate(us) if re.search(KW[k], u)), -1) for k, g in zip(SYMPTOMS, y) if g]
    return (np.arange(len(us)) < max(f, default=-1)).astype(np.float32)


def hazlab(us, y):
    """증상별 첫 언급까지 남은 거리 이산 위험률 라벨, 구간 [1-2][3-5][6-10][11+]. 언급 없는 정답은 통화 끝에서 중도절단.
    반환 (구간 번호, 사건 여부, 위험 집합, 이미 언급됨) 각 [T, 9]. 마지막 것은 글만으로 계산(추론에도 씀)."""
    N = len(us); t = np.arange(N)[:, None]
    T = np.array([next((j for j, u in enumerate(us) if re.search(KW[k], u)), N) for k in SYMPTOMS])[None]
    risk = (y[None] > 0) & (T > t); ev = (T < N) & risk
    d = np.where(T < N, T - t, N - 1 - t)
    ns = np.where(ev, (d > 2).astype(int) + (d > 5) + (d > 10), (d >= 2).astype(int) + (d >= 5) + (d >= 10))
    return (ns * risk).astype(np.int64), ev.astype(np.float32), risk.astype(np.float32), (T <= t)


def build(label_dir, ids):
    files, n_utt, gold = load_targets(str(label_dir), ids=ids)
    items = []
    for fn, n, g in zip(files, n_utt, gold):
        d = json.load(open(label_dir / fn, encoding="utf-8"))
        us = sorted(d["utterances"], key=lambda q: (q["startAt"], q["endAt"]))
        ids_, ends = [], []
        for q in us:
            pre = ("\n" + ("요원: " if q.get("speaker") == 0 else "신고자: ")) if a.speaker else " "   # 발화 화자(그 발화 자체의 라벨)
            t = tok(pre + str(q.get("text") or ""), add_special_tokens=False)["input_ids"] or [tok.eos_token_id]
            ids_ += t
            ends.append(min(len(ids_), a.maxlen) - 1)     # 잘린 뒤 발화는 마지막 위치(그때까지 본 것만)
        it = dict(ids=ids_[:a.maxlen], ends=ends, y=g.astype(np.float32))
        if a.rem_w > 0 or a.haz_w > 0:   # 정지용 보조 목표 (정답·전사로만 만들고 입력에는 안 들어감)
            tx = [str(q.get("text") or "") for q in us]
            it["rem"], it["hz"] = remain(tx, g), hazlab(tx, g)
        items.append(it)
    return files, n_utt, gold, items


fit_ids = {l.strip() for l in open(ROOT / "outputs/yj/fit.txt") if l.strip()}
dev_ids = {l.strip() for l in open(ROOT / "scripts/ledger_splits/dev.txt") if l.strip()}
_, _, _, fit = build(ROOT / "data/train_json", fit_ids)
dev = build(ROOT / "data/train_json", dev_ids)
val = build(ROOT / "data/valid/json", None)
if a.smoke:
    fit = fit[:a.smoke]
print(f"fit {len(fit)} / dev {len(dev[3])} / valid {len(val[3])}, {a.maxlen}토큰 넘는 fit 통화 "
      f"{sum(it['ends'][-1] == a.maxlen - 1 for it in fit)}", flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_use_double_quant=True)
base = AutoModel.from_pretrained(a.model, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
net = get_peft_model(base, lora)
R1, HZ = int(a.rem_w > 0), int(a.haz_w > 0)
head = torch.nn.Linear(base.config.hidden_size, 9 + R1 + 36 * HZ).cuda()
torch.nn.init.zeros_(head.bias)
torch.nn.init.normal_(head.weight, std=0.01)
if a.init_from:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    res = set_peft_model_state_dict(net, load_file(str(Path(a.init_from) / "adapter_model.safetensors")))
    assert not getattr(res, "unexpected_keys", []), res.unexpected_keys
    head.load_state_dict(torch.load(Path(a.init_from) / "head.pt", map_location="cuda"))
    print(f"이어 학습 시작점: {a.init_from}", flush=True)
net.print_trainable_parameters()


def forward(it):
    ids = torch.tensor([it["ids"]], device="cuda")
    h = net(input_ids=ids).last_hidden_state[0]                       # (L, d)
    return head(h[torch.tensor(it["ends"], device="cuda")].float())  # (T, 9)


@torch.no_grad()
def predict(items):
    net.eval()
    out = [torch.sigmoid(forward(it)).cpu().numpy() for it in items]
    net.train()
    return np.concatenate(out)


def check_stream(items, k):
    """앞 발화만 넣은 결과와 전체를 넣은 결과가 같은지 (미래 정보 누수 검사)."""
    worst = 0.0
    with torch.no_grad():
        net.eval()
        for it in items[:k]:
            full = torch.sigmoid(forward(it))
            t = len(it["ends"]) // 2
            pre = dict(ids=it["ids"][:it["ends"][t] + 1], ends=it["ends"][:t + 1])
            worst = max(worst, (torch.sigmoid(forward(pre)) - full[:t + 1]).abs().max().item())
        net.train()
    print(f"[check_stream] 통화 {k}개, 접두 vs 전체 최대 확률 차 {worst:.2e}", flush=True)


pi = np.stack([it["y"] for it in fit]).mean(0)
pw = torch.tensor(((1 - pi) / pi) ** a.pos_weight, dtype=torch.float32, device="cuda")
bc = torch.ones(len(SYMPTOMS), dtype=torch.float32, device="cuda")   # 증상별 놓침 벌점 배수 (학습 손실만)
for kv in [t for t in a.tv_beta_cls.split(",") if t]:
    k_, v_ = kv.split("="); bc[SYMPTOMS.index(k_)] = float(v_)
opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.requires_grad], "lr": a.lr},
                         {"params": head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
steps = len(fit) * a.epochs // a.accum
sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)
net.train()
t0, run = time.time(), 0.0
for ep in range(1, a.epochs + 1):
    order = list(range(len(fit)))
    random.shuffle(order)
    for k, i in enumerate(order):
        it = fit[i]
        z = forward(it)
        lg, zr, zh = z[:, :9], z[:, 9:9 + R1], z[:, 9 + R1:]
        y = torch.from_numpy(it["y"]).cuda()[None].expand_as(lg)
        loss = a.bce_w * torch.nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)   # 통화 안 순간 평균
        if a.jacc_w > 0:
            p = torch.sigmoid(lg)
            tp = (p * y).sum(-1)   # bc가 전부 1이면 Σ(p + y − p·y)와 같은 soft Jaccard
            loss = loss + a.jacc_w * (1 - tp / (tp + (p * (1 - y)).sum(-1) + ((1 - p) * y * bc).sum(-1)).clamp_min(1e-6)).mean()
        if R1:
            loss = loss + a.rem_w * torch.nn.functional.binary_cross_entropy_with_logits(zr[:, 0], torch.from_numpy(it["rem"]).cuda())
        if HZ:   # Logistic-Hazard: 사건 전 구간은 생존(−log σ(−z)), 사건 구간은 사건(−log σ(z)), 위험 집합에서만
            ns, ev, rk = (torch.from_numpy(it["hz"][j]).cuda() for j in range(3))
            zz = zh.view(-1, 9, 4); ar = torch.arange(4, device=zz.device); ls = torch.nn.functional.logsigmoid
            hl = (((ar < ns[..., None]) * -ls(-zz) + (ar == ns[..., None]) * ev[..., None] * -ls(zz)).sum(-1) * rk).sum(1) / 9
            loss = loss + a.haz_w * hl.mean()
        (loss / a.accum).backward()
        run += loss.item()
        if (k + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad] + list(head.parameters()), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        if (k + 1) % 400 == 0:
            el = time.time() - t0
            print(f"ep{ep} {k + 1}/{len(fit)} loss {run / 400:.4f} {el:.0f}s "
                  f"(에폭당 예상 {el / ((ep - 1) * len(fit) + k + 1) * len(fit) / 3600:.1f}h)", flush=True)
            run = 0.0
    if ep == 1:
        check_stream(dev[3], a.check_stream)
    out = ROOT / "outputs/m4/ledger" / f"{a.tag}{'-smoke' if a.smoke else ''}-ep{ep}"
    out.mkdir(parents=True, exist_ok=True)
    for name, (files, n_utt, gold, items) in (("dev", dev), ("valid", val)):
        P = predict(items)
        if R1 or HZ:   # 보조 출력 → 정지 특징 [rem, P(5발화 안 첫 언급) 9, q = p·(언급 전)·P5 9, s = Π(1−q)] (팀원 qjhaz와 같은 꼴)
            A = [P[:, 9:9 + R1]]
            if HZ:
                h = P[:, 9 + R1:].reshape(-1, 9, 4); p5 = 1 - (1 - h[..., 0]) * (1 - h[..., 1])
                said = np.concatenate([hazlab([str(q.get("text") or "") for q in sorted(json.load(open(
                    (ROOT / ("data/train_json" if name == "dev" else "data/valid/json")) / fn, encoding="utf-8"))["utterances"],
                    key=lambda q: (q["startAt"], q["endAt"]))], np.zeros(9))[3] for fn in files])
                qq = P[:, :9] * ~said * p5
                A += [p5, qq, np.prod(1 - qq, 1, keepdims=True)]
            np.savez(out / f"aux_{name}.npz", aux=np.concatenate(A, 1).astype(np.float32), label_files=np.array(files), n_utt=n_utt)
            P = P[:, :9]
        save_probs(out / f"{name}.npz", files, n_utt, P,
                   dict(model=f"{a.model} NF4 + LoRA r{a.r}, 발화 끝 hidden → Linear(9), {a.maxlen}토큰, 스트리밍",
                        train="fit만", epoch=ep, seed=a.seed))
        if name == "dev":
            S = EvalSet(files, n_utt, gold)
            print(f"[dev ep{ep}] 공식 4-1 top1 {per_call_41(S, dec_top1(P)).mean():.4f} | "
                  f"엄격 p≥0.5 {per_call_41(S, P >= 0.5).mean():.4f}", flush=True)
    ck = ROOT / "outputs/m4" / f"ckpt_{a.tag}{'_smoke' if a.smoke else ''}" / f"ep{ep}"
    net.save_pretrained(ck)
    torch.save(head.state_dict(), ck / "head.pt")
    print(f"에폭 {ep} 저장 {out} {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
