"""도메인 적응 사전학습 (TAPT) — 분류 학습 전에 119 전사로 마스크 언어모델링을 이어서 한다.

klue/roberta-large 는 뉴스·위키·댓글로 사전학습됐다. 119 통화 전사는 두 화자가 교차하고
추임새가 절반인 음성인식 결과물이라 그 분포와 거리가 멀다. 지금까지는 분류 라벨
(노이즈 있음)로만 이 분포에 적응시켰다. MLM 은 라벨을 쓰지 않으므로 라벨 노이즈와
무관하게 표현을 도메인에 맞춘다 (Gururangan et al. 2020, "Don't Stop Pretraining").

train 폴더 29,200건의 텍스트만 쓴다. valid 폴더는 쓰지 않는다.
"""
import argparse
import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, get_linear_schedule_with_warmup)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="klue/roberta-large")
CACHE = os.environ.get("DCC_CACHE", r"C:\dcc_work\cache")   # 리눅스(Colab)에서는 DCC_CACHE 로 지정
ap.add_argument("--out", default=os.path.join(CACHE, "tapt_rl"))
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--mlm", type=float, default=0.15)     # 가리는 토큰 비율
ap.add_argument("--wwm", action="store_true")          # 어절 단위로 가린다 (서브워드 조각이 아니라)
a = ap.parse_args()
torch.manual_seed(0)

c = pd.read_parquet(os.path.join(CACHE, "calls.parquet"))
txt = c.text[c.fold != "valid"].tolist()
print(f"MLM 대상 {len(txt)}건 (valid 제외)", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
net = AutoModelForMaskedLM.from_pretrained(a.model).to("cuda")
# 어절 단위 마스킹은 토큰이 어느 글자에서 왔는지(offset)를 봐야 어절 경계를 안다
enc = [tok(t, truncation=True, max_length=512) for t in txt]
class WholeWordMask:
    """토큰을 어절 단위로 묶어 무작위로 마스킹한다.
    klue 토크나이저는 이어지는 조각을 '##'로 표시하며, 기본 WholeWordMask 콜레이터는 조각 하나만 가리므로 이를 기준으로 어절 단위 마스커를 직접 구현한다."""
    def __init__(self, tok, p): """토크나이저와 어절 마스킹 비율을 저장한다."""; self.tok, self.p = tok, p
    def __call__(self, feats):
        """배치의 토큰을 어절 단위로 마스킹하고 MLM 학습 입력을 만든다.
        input_ids는 패딩된 토큰이며, labels에는 마스킹된 원래 토큰 ID와 나머지 위치의 -100을 담는다."""
        ids = [torch.tensor(f["input_ids"]) for f in feats]
        L = max(map(len, ids)); pad = self.tok.pad_token_id
        X = torch.full((len(ids), L), pad); Y = torch.full((len(ids), L), -100)
        for r, x in enumerate(ids):
            X[r, :len(x)] = x
            toks = self.tok.convert_ids_to_tokens(x.tolist())
            groups, cur = [], []
            for i, tk in enumerate(toks):
                if tk in self.tok.all_special_tokens: continue
                if tk.startswith("##") and cur: cur.append(i)
                else:
                    if cur: groups.append(cur)
                    cur = [i]
            if cur: groups.append(cur)
            n = max(1, int(round(len(groups) * self.p)))
            for g in [groups[j] for j in torch.randperm(len(groups))[:n]]:
                for i in g:
                    Y[r, i] = x[i]; X[r, i] = self.tok.mask_token_id
        return {"input_ids": X, "attention_mask": (X != pad).long(), "labels": Y}

coll = WholeWordMask(tok, a.mlm) if a.wwm else DataCollatorForLanguageModeling(tok, mlm_probability=a.mlm)
tr = DataLoader(enc, batch_size=a.bs, shuffle=True, collate_fn=coll, drop_last=True)
steps = len(tr) // a.accum * a.epochs
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

t0 = time.time()
for ep in range(a.epochs):
    tot, n = 0.0, 0
    for i, b in enumerate(tr):
        with torch.autocast("cuda", torch.bfloat16):
            loss = net(**{k: v.to("cuda") for k, v in b.items()}).loss
        (loss / a.accum).backward()
        tot += loss.item(); n += 1
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if i % 500 == 0:
            print(f"ep{ep} {i}/{len(tr)} mlm loss {tot/n:.4f} {time.time()-t0:.0f}s", flush=True)
    print(f"== ep{ep} 평균 mlm loss {tot/n:.4f}", flush=True)

net.save_pretrained(a.out)
tok.save_pretrained(a.out)
print("저장:", a.out)
