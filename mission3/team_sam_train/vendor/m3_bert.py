"""M3: Korean RoBERTa multi-label (9 sigmoid heads), per-class thresholds tuned on dev."""
import os, sys, time, math, argparse
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(__file__))
from metric import SYMPTOMS, macro_f1

CACHE = os.environ.get("DCC_CACHE", r"C:\dcc_work\cache")   # 리눅스(Colab)에서는 DCC_CACHE 로 지정
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="klue/roberta-large")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--maxlen", type=int, default=512)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only", type=int, default=-1)  # 이 증상 하나만 학습 (전용 모델)
ap.add_argument("--headtail", type=int, default=0)  # >0 이면 앞 N + 뒤 (maxlen-N) 토큰을 쓴다
ap.add_argument("--pii", default="keep", choices=["keep", "drop", "mask"])  # [개인정보] 처리
ap.add_argument("--posw", type=float, default=0.0)   # >0 이면 희귀 클래스 손실 가중
ap.add_argument("--sep", action="store_true")        # 발화 경계에 구분자 삽입
ap.add_argument("--oversample", type=float, default=0.0)  # 희귀 클래스 샘플 복제 배수
ap.add_argument("--rdrop", type=float, default=0.0)  # R-Drop 계수
ap.add_argument("--clean", type=float, default=0.0)   # 1차 모델이 크게 틀린 상위 x% 제거
ap.add_argument("--distill", type=float, default=0.0) # 1차 모델 확률을 정답에 섞는 비율
ap.add_argument("--symsent", action="store_true")     # 증상 언급 문장만 추출
ap.add_argument("--en", action="store_true")          # 영어 번역문으로 학습 (m3_tr.py 가 만든 캐시)
ap.add_argument("--fgm", type=float, default=0.0)      # 임베딩 적대적 섭동 크기 (FGM)
ap.add_argument("--fp32", action="store_true")         # bf16 autocast 끄기
ap.add_argument("--msd", type=int, default=0)          # multi-sample dropout: 헤드 앞 드롭아웃을 N번 뽑아 평균
ap.add_argument("--mixup", type=float, default=0.0)    # manifold mixup 의 Beta(alpha, alpha)
ap.add_argument("--keep", default="")              # 이 클래스들만 학습 (쉼표 구분 인덱스)
ap.add_argument("--excl", type=int, default=-1)        # 이 클래스를 타깃에서 제외하고 학습
ap.add_argument("--aux", action="store_true")         # 타깃 밖 증상 22종을 보조 타깃으로 함께 학습
ap.add_argument("--swa", type=int, default=0)         # 마지막 N 에폭 가중치 평균
ap.add_argument("--tag", default="large")
ap.add_argument("--frac", type=float, default=1.0)  # learning-curve subsampling of the fit split
ap.add_argument("--loss", default="bce", choices=["bce", "smooth", "asl", "softf1", "softf1m", "focal"])
ap.add_argument("--pw", default="")                    # 증상별 양성 가중치를 직접 지정 (쉼표 구분 9개)
ap.add_argument("--th05", action="store_true")         # 임계값 0.5 고정: 에폭 선택·채점을 전부 0.5 로
ap.add_argument("--smooth", type=float, default=0.05)   # label smoothing epsilon
ap.add_argument("--pool", default="cls", choices=["cls", "mean", "cls_mean", "last", "max", "cls_max", "cls4"])
ap.add_argument("--llrd", type=float, default=1.0)      # layer-wise lr decay (1.0 = off)
ap.add_argument("--utt_drop", type=float, default=0.0)  # randomly drop this share of utterances per epoch
ap.add_argument("--freeze_emb", action="store_true")    # frees ~3 GB on a 250k-vocab model
ap.add_argument("--lora", type=int, default=0)          # LoRA rank; >0 enables it (for decoder LLMs)
ap.add_argument("--load_4bit", action="store_true")
ap.add_argument("--lora_all", action="store_true")
ap.add_argument("--base32", action="store_true")
ap.add_argument("--gc", action="store_true")           # gradient checkpointing (큰 모델 활성화 메모리 절감)
ap.add_argument("--train_top", type=int, default=0)    # >0 이면 인코더 상위 N층 + 분류층만 학습 (나머지 고정)       # LoRA 시 기본 가중치를 fp32 로 유지 (A100 등 큰 VRAM)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--sam", type=float, default=0.0)
ap.add_argument("--elr", type=float, default=0.0)        # >0 이면 ELR(early-learning regularization) 비중 — 잡음 라벨 암기 억제
ap.add_argument("--elr_beta", type=float, default=0.7)   # ELR 예측 이동평균 계수
ap.add_argument("--snap", action="store_true")           # 에폭마다 코사인 재시작 + 에폭별 예측 평균(스냅샷 앙상블)을 {tag}avg 로 저장
ap.add_argument("--supcon", type=float, default=0.0)     # >0 이면 라벨이 겹치는 통화끼리 벡터를 가깝게 하는 대조 손실을 이 비중으로 추가
ap.add_argument("--supq", type=int, default=512)         # 대조 손실용 과거 벡터 저장 개수
ap.add_argument("--mlm", type=float, default=0.0)        # >0 이면 분류와 함께 빈칸 맞히기 손실을 이 비중으로 같이 학습        # SAM 반경 rho (예 0.05). 0 이면 끔
ap.add_argument("--ema", type=float, default=0.0)        # >0 이면 가중치 지수이동평균(EMA)으로 평가·저장 (예 0.999)
ap.add_argument("--head_lr", type=float, default=0.0)    # >0 이면 분류층만 이 학습률 (인코더는 --lr)
ap.add_argument("--reinit", type=int, default=0)         # 인코더 상위 N층을 다시 초기화하고 파인튜닝
ap.add_argument("--fillers", action="store_true")        # "예예예", "네, 네, 네" 같은 반복 추임새를 하나로 접는다
ap.add_argument("--wd", type=float, default=0.01)        # weight decay
ap.add_argument("--warmup", type=float, default=0.06)    # 워밍업 비율
ap.add_argument("--cosine", action="store_true")         # 선형 대신 코사인 감쇠
ap.add_argument("--init", default="")                    # 이 태그의 체크포인트에서 이어서 학습 (2단계 학습)
ap.add_argument("--subset", default="")                  # fit 행에 대한 bool npy — 이 샘플만 학습    # 분류층 앞 드롭아웃
ap.add_argument("--full", action="store_true")           # dev 도 학습에 넣는다 (임계값·에폭이 고정된 구성 전용)     # LoRA 를 모든 선형층에 (Llama 식 이름이 아닌 모델용)
a = ap.parse_args()
torch.manual_seed(a.seed)

c = pd.read_parquet(os.path.join(CACHE, "calls.parquet"))
if a.en:
    # 번역은 전 샘플에 동일 적용하므로 라벨 의존 전처리가 아니다. 추론 때도 같은 번역기를 태운다.
    EN = pd.read_parquet(os.path.join(CACHE, "m3_en.parquet")).set_index("call_id").loc[c.call_id].text_en
    c = c.copy(); c["text"] = EN.values
    print("영어 번역문 사용:", c.text.iloc[0][:80], flush=True)
if a.sep:
    UU = pd.read_parquet(os.path.join(CACHE, "call_utts.parquet")).set_index("call_id").loc[c.call_id].utts
    c = c.copy(); c["text"] = [" | ".join(u) for u in UU]   # 발화 경계를 명시
    print("발화 구분자 삽입", flush=True)
if a.fillers:
    import re as _re
    # 통화의 절반이 추임새다. 같은 말이 연달아 나오면 하나만 남긴다 (라벨 무관, 전 샘플 동일 적용).
    _pat = _re.compile(r"(예|네|아|어|응|음|그|저|이|뭐)(?:[,.]?\s*\1)+")
    c = c.copy(); c["text"] = [_pat.sub(r"\1", t) for t in c.text]
    print(f"추임새 접기: 평균 {np.mean([len(t) for t in c.text]):.0f}자", flush=True)
if a.pii != "keep":
    # 발화의 12%가 통째로 [개인정보] 로 치환돼 있다 — 정보가 없으면서 토큰만 차지한다.
    # 라벨과 무관하게 전 샘플에 동일 적용하므로 규칙에 저촉되지 않는다 (추론도 동일 처리).
    rep = "" if a.pii == "drop" else "[MASK]"
    c = c.copy(); c["text"] = c.text.str.replace("[개인정보]", rep, regex=False).str.replace("  +", " ", regex=True).str.strip()
    print(f"[개인정보] -> {a.pii}", flush=True)
Y = np.stack([c.symptoms.str.split("|").apply(lambda s, k=k: int(k in s)) for k in SYMPTOMS], 1).astype(np.float32)
NC = 9
if a.only >= 0:
    # 증상 하나에만 전념하는 모델. 헤드가 1개라 다른 증상과 가중치를 나눠 쓰지 않는다.
    Y = Y[:, a.only:a.only + 1]; NC = 1
    print(f"전용 모델: {SYMPTOMS[a.only]}", flush=True)
NAMES = [SYMPTOMS[a.only]] if a.only >= 0 else list(SYMPTOMS)
if a.keep:
    # 전용 모델(--only)은 오심을 .381 로 떨어뜨렸다. 오심의 어휘 단서가 구토·어지러움의
    # 단어이기 때문이다. 도움 되는 클래스만 남기고 무관한 헤드는 뺀다.
    KEEP = [int(x) for x in a.keep.split(",")]
    Y = Y[:, KEEP]; NC = len(KEEP); NAMES = [SYMPTOMS[i] for i in KEEP]
    print(f"유지: {NAMES}", flush=True)
if a.excl >= 0:
    # 노이즈가 심한 타깃을 빼면 나머지가 간섭을 덜 받는가. 뺀 클래스는 다른 모델에서 채운다.
    KEEP = [i for i in range(9) if i != a.excl]
    Y = Y[:, KEEP]; NC = len(KEEP); NAMES = [SYMPTOMS[i] for i in KEEP]
    print(f"제외: {SYMPTOMS[a.excl]} → {NC}개 학습", flush=True)
NE = NC        # 채점 대상 클래스 수. 보조 라벨은 학습만 하고 채점하지 않는다.
if a.aux:
    # 타깃 밖 증상 22종을 보조 타깃으로 함께 학습한다. 출력·채점은 9종 그대로.
    # 오심처럼 텍스트 단서가 없는 클래스는 동반 증상 패턴이 유일한 추가 신호다.
    A = np.load(os.path.join(CACHE, "m3_aux.npy"))
    Y = np.hstack([Y, A]); NC = Y.shape[1]
    print(f"보조 라벨 {A.shape[1]}종 추가 → 헤드 {NC}개 (채점은 {NE}종)", flush=True)
if a.symsent:
    import re
    PAT = ("열이|고열|열나|체온|뜨겁|토했|토하|구토|게워|머리가 아|두통|배가 아|복통|명치|"
           "어지러|현기증|찢어|베였|피가 나|상처|메스꺼|울렁|구역질|기운이|힘이 없|축 늘어|"
           "기력|숨이|호흡|숨쉬|가쁘|아파|아프|통증|다쳤|쓰러")
    UU = pd.read_parquet(os.path.join(CACHE, "call_utts.parquet")).set_index("call_id").loc[c.call_id].utts
    c = c.copy()
    c["text"] = [" ".join([u for u in us if re.search(PAT, u)]) or " ".join(us[:5]) for us in UU]
    print("증상 언급 문장만 추출", flush=True)
masks = {f: (c.fold == f).values for f in ("fit", "dev", "valid")}
if a.full:
    # 0.5 고정·가중치 고정·2에폭 고정이면 dev 가 결정할 것이 없다. 학습에 넣는다.
    # 이후 찍히는 dev 점수는 학습 데이터에 대한 점수라 참고용일 뿐이다.
    masks["fit"] = masks["fit"] | masks["dev"]
    print(f"dev 를 학습에 포함 → fit {masks['fit'].sum()}건", flush=True)
if a.clean > 0 or a.distill > 0:
    # 1차 모델(제출본)의 dev/valid 예측을 이용해 학습 데이터를 손본다
    ref = np.load(os.path.join(CACHE, "m3_ref_fit.npy"))   # fit 에 대한 1차 예측
    if a.clean > 0:
        err = np.abs(ref - Y[masks["fit"]]).max(1)
        keep = err < np.quantile(err, 1 - a.clean)
        idx = np.flatnonzero(masks["fit"])[keep]
        m = np.zeros(len(c), bool); m[idx] = True; masks["fit"] = m
        print(f"노이즈 제거: {keep.sum()}/{len(keep)} 유지", flush=True)
    if a.distill > 0:
        Y[masks["fit"]] = (1 - a.distill) * Y[masks["fit"]] + a.distill * ref[: masks["fit"].sum()]
        print(f"자기증류 {a.distill}", flush=True)
if a.subset:
    sub = np.load(a.subset).astype(bool); idx = np.flatnonzero(masks["fit"])[sub]
    m_ = np.zeros(len(c), bool); m_[idx] = True; masks["fit"] = m_
    print(f"부분집합 학습: {m_.sum()}건", flush=True)
if a.frac < 1.0:   # keep dev/valid whole; shrink only what the model learns from
    keep = np.random.default_rng(0).permutation(np.flatnonzero(masks["fit"]))[:int(a.frac * masks["fit"].sum())]
    m = np.zeros(len(c), bool); m[keep] = True; masks["fit"] = m
    print(f"learning-curve run: fit n={m.sum()}", flush=True)
try:
    tok = AutoTokenizer.from_pretrained(a.model)
except Exception as e:
    # some sentencepiece checkpoints ship a tokenizer.json this transformers cannot parse
    print(f"fast tokenizer failed ({type(e).__name__}), falling back to slow", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token      # Llama·GPT-NeoX 계열은 패딩 토큰이 없다


UTTS = (pd.read_parquet(os.path.join(CACHE, "call_utts.parquet"))
        .set_index("call_id").loc[c.call_id].utts.tolist()) if a.utt_drop > 0 else None


class DS(Dataset):
    """학습 데이터에서 발화를 무작위로 제외해 특정 표현에 대한 의존을 줄이는 데이터셋이다.
    학습 시 매 조회마다 발화 일부를 다시 뽑아 살아남는 근거에 모델이 의존하도록 한다."""
    def __init__(self, m, train=False):
        """마스크에 해당하는 통화의 텍스트와 라벨을 데이터셋에 저장한다.
        m은 전체 통화 중 선택할 행을 가리키며, train은 학습 분할 여부를 나타낸다."""
        self.idx = np.flatnonzero(m); self.t = c.text.values[m]; self.y = Y[m]
        self.train = train and a.utt_drop > 0; self.train_split = train
    def __len__(self): """데이터셋에 포함된 통화 수를 반환한다."""; return len(self.t)
    def __getitem__(self, i):
        """인덱스에 해당하는 통화 텍스트와 라벨을 반환한다.
        학습 시 발화를 무작위로 남기며, ELR 학습에서는 라벨 뒤에 데이터셋 내 인덱스를 덧붙인다."""
        y = np.concatenate([self.y[i], [i]]).astype(np.float32) if (a.elr > 0 and self.train_split) else self.y[i]
        if not self.train:
            return self.t[i], y
        us = UTTS[self.idx[i]]
        keep = [u for u in us if np.random.rand() > a.utt_drop] or us
        return " ".join(keep), y


def collate(b):
    """텍스트와 라벨 묶음을 모델 입력 배치로 변환한다.
    앞·뒤 자르기 옵션이 켜지면 양쪽 문맥을 보존하고, 결과는 토크나이저 입력과 라벨 텐서다."""
    txt, y = zip(*b)
    if a.headtail:
        # 앞에서만 자르면 통화 끝부분이 통째로 사라진다. 같은 예산 안에서 앞뒤를 함께 남긴다.
        keep = []
        for t in txt:
            ids = tok(t, add_special_tokens=False)["input_ids"]
            budget = a.maxlen - 2
            if len(ids) > budget:
                head = a.headtail; tail = budget - head
                ids = ids[:head] + ids[-tail:]
            keep.append([tok.cls_token_id] + ids + [tok.sep_token_id])
        L = max(len(x) for x in keep)
        I = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        M = torch.zeros(len(b), L, dtype=torch.long)
        for i, x in enumerate(keep):
            I[i, :len(x)] = torch.tensor(x); M[i, :len(x)] = 1
        from transformers import BatchEncoding
        e = BatchEncoding({"input_ids": I, "attention_mask": M})
    else:
        e = tok(list(txt), truncation=True, max_length=a.maxlen, padding=True, return_tensors="pt")
    return e, torch.tensor(np.stack(y))


class Net(torch.nn.Module):
    """사전학습 언어 모델 인코더와 증상 분류 헤드를 구성하는 신경망이다."""
    def __init__(self):
        """선택한 사전학습 인코더와 분류층을 초기화한다.
        옵션에 따라 MLM 헤드, LoRA, 상위층 재초기화·학습 및 그래디언트 체크포인팅을 적용한다."""
        super().__init__()
        # LoRA 기본 가중치를 bf16 으로 올리면 어댑터도 bf16 이 되어, 학습률 1e-4 의 갱신이 bf16 정밀도에
        # 묻혀 거의 배우지 못한다 (xlm-roberta-xl 이 2에폭 뒤에도 손실 0.6). VRAM 이 넉넉하면 fp32 로 둔다.
        kw = {"dtype": torch.bfloat16} if (a.lora and not a.base32) else {}
        if a.mlm > 0:
            # 도메인 적응을 파인튜닝 중에도 이어간다: 같은 배치에 빈칸 맞히기 손실을 더해 인코더가 라벨 노이즈에만
            # 끌려가지 않게 붙잡는다. tapt_rl 에 저장된 lm_head 를 그대로 쓴다.
            from transformers import AutoModelForMaskedLM
            mlm = AutoModelForMaskedLM.from_pretrained(a.model, **kw)
            self.enc, self.lm_head = mlm.base_model, mlm.lm_head
        else:
            self.enc = AutoModel.from_pretrained(a.model, **kw)
        if a.reinit > 0:
            # 상위 층은 사전학습 목적(MLM)에 특화돼 있어 분류에는 오히려 방해가 될 수 있다 (Zhang et al. 2021)
            for layer in self.enc.encoder.layer[-a.reinit:]:
                layer.apply(self.enc._init_weights)
            print(f"상위 {a.reinit}층 재초기화", flush=True)
        if a.lora:
            # a decoder LLM is far too large to tune fully on 12 GB; LoRA touches only the
            # attention/MLP projections and leaves the pretrained weights frozen
            from peft import LoraConfig, get_peft_model
            self.enc = get_peft_model(self.enc, LoraConfig(
                r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05, bias="none",
                # GPT-NeoX(polyglot-ko) 는 모듈 이름이 달라서 --lora_all 로 모든 선형층을 잡는다
                target_modules="all-linear" if a.lora_all else
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
            self.enc.print_trainable_parameters()
            # 기본 가중치는 bf16 으로 두되(메모리), 학습되는 LoRA 어댑터만 fp32 로 올린다.
            # 어댑터가 bf16 이면 작은 갱신이 정밀도에 묻혀 거의 배우지 못한다 (xlm-roberta-xl 사례).
            for p_ in self.enc.parameters():
                if p_.requires_grad: p_.data = p_.data.float()
        if a.gc:
            self.enc.gradient_checkpointing_enable()
            if hasattr(self.enc.config, 'use_cache'): self.enc.config.use_cache = False
        if a.train_top > 0:
            # LoRA 가 안 붙는 구조(xlm-roberta-xl)용: 상위 N층만 통째로 학습
            for p_ in self.enc.parameters(): p_.requires_grad = False
            for layer in self.enc.encoder.layer[-a.train_top:]:
                for p_ in layer.parameters(): p_.requires_grad = True
            n_ = sum(p_.numel() for p_ in self.enc.parameters() if p_.requires_grad)
            print(f'상위 {a.train_top}층만 학습: {n_/1e6:.0f}M', flush=True)
        self.drop = torch.nn.Dropout(a.dropout)
        hid = getattr(self.enc.config, "hidden_size", None) or self.enc.config.text_config.hidden_size
        self.head = torch.nn.Linear(hid * (4 if a.pool == "cls4" else 2 if a.pool in ("cls_mean", "cls_max") else 1), NC)
    def forward(self, _mix=None, **e):
        """인코더 표현을 풀링해 각 증상의 로짓을 계산한다.
        반환 텐서의 모양은 [배치, 출력 클래스]이며, 설정에 따라 문장 벡터 mixup과 다중 드롭아웃을 적용한다."""
        if a.pool == "cls4":
            # 마지막 4개 층의 CLS 를 이어 붙인다. 층마다 잡는 정보가 달라 마지막 층만 쓰는 것보다 안정적일 때가 있다.
            hs = self.enc(**e, output_hidden_states=True).hidden_states
            return self.head(self.drop(torch.cat([x[:, 0].float() for x in hs[-4:]], 1)))
        h = self.enc(**e).last_hidden_state.float()
        if a.pool == "last":
            # causal LM: only the final token has attended to the whole call
            idx = e["attention_mask"].sum(1) - 1
            v = h[torch.arange(len(h), device=h.device), idx]
        elif a.pool == "cls":
            v = h[:, 0]
        elif a.pool in ("max", "cls_max"):
            # 증상이 통화에서 한 번만 스치듯 언급되면 평균·CLS 에서 묻힌다.
            # 토큰 위치별 최댓값을 쓰면 가장 강한 근거 하나가 그대로 살아남는다.
            mask = e["attention_mask"].unsqueeze(-1).bool()
            mx = h.masked_fill(~mask, -1e4).max(1).values
            v = mx if a.pool == "max" else torch.cat([h[:, 0], mx], 1)
        else:
            mask = e["attention_mask"].unsqueeze(-1).float()
            mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            v = mean if a.pool == "mean" else torch.cat([h[:, 0], mean], 1)
        if _mix is not None:
            # 문장 벡터 수준에서 두 통화를 섞는다. 토큰을 섞을 수 없는 텍스트에서 mixup 을 쓰는 방법.
            perm, lam = _mix
            v = lam * v + (1 - lam) * v[perm]
        self._v = v
        if a.msd > 1 and self.training:
            return torch.stack([self.head(self.drop(v)) for _ in range(a.msd)]).mean(0)
        return self.head(self.drop(v))


dev_ = "cuda"
def _load_init(net):
    """지정된 캐시 체크포인트의 가중치를 네트워크에 불러온다.
    초기화 태그가 비어 있으면 전달된 네트워크를 그대로 반환한다."""
    if a.init:
        ck = torch.load(os.path.join(CACHE, f"m3_{a.init}.pt"), weights_only=False, map_location="cpu")
        net.load_state_dict(ck["state"]); print(f"초기화: m3_{a.init}.pt", flush=True)
    return net
net = Net().to(dev_)
net = _load_init(net)
if a.freeze_emb:
    # a 250k-token embedding table is most of XLM-R's parameters and needs no tuning here;
    # freezing it drops its gradient + Adam moments and keeps the run inside 12 GB
    for p_ in net.enc.get_input_embeddings().parameters():
        p_.requires_grad = False
    print(f"embeddings frozen: {sum(p_.numel() for p_ in net.parameters() if p_.requires_grad)/1e6:.0f}M trainable",
          flush=True)
if a.oversample > 0:
    rare = Y[masks["fit"]].mean(0)
    w = (Y[masks["fit"]] / np.clip(rare, 1e-6, None)).max(1) ** a.oversample
    _sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double),
                                                      num_samples=int(masks["fit"].sum()), replacement=True)
    print("희귀 클래스 오버샘플링 적용", flush=True)
else:
    _sampler = None
tr = DataLoader(DS(masks["fit"], train=True), sampler=_sampler, batch_size=a.bs, shuffle=(_sampler is None), collate_fn=collate, drop_last=True)
steps = len(tr) // a.accum * a.epochs
if a.llrd < 1.0:
    # lower layers already encode general Korean; let them move less than the task head
    n_layer = net.enc.config.num_hidden_layers
    groups, seen = [], set()
    for i in range(n_layer, -1, -1):
        pref = "embeddings." if i == 0 else f"encoder.layer.{i-1}."
        ps = [p_ for n_, p_ in net.enc.named_parameters() if n_.startswith(pref)]
        seen.update(id(p_) for p_ in ps)
        if ps:
            groups.append({"params": ps, "lr": a.lr * a.llrd ** (n_layer - i)})
    groups.append({"params": [p_ for p_ in net.parameters() if id(p_) not in seen], "lr": a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
elif a.head_lr > 0:
    # 무작위 초기화된 분류층은 사전학습된 인코더보다 크게 움직여야 한다
    hp = [p_ for n_, p_ in net.named_parameters() if n_.startswith("head.")]
    ep_ = [p_ for n_, p_ in net.named_parameters() if not n_.startswith("head.") and p_.requires_grad]
    opt = torch.optim.AdamW([{"params": ep_, "lr": a.lr}, {"params": hp, "lr": a.head_lr}], lr=a.lr, weight_decay=a.wd)
else:
    opt = torch.optim.AdamW([p_ for p_ in net.parameters() if p_.requires_grad], lr=a.lr, weight_decay=a.wd)
if a.snap:
    from transformers import get_cosine_with_hard_restarts_schedule_with_warmup
    sch = get_cosine_with_hard_restarts_schedule_with_warmup(opt, int(a.warmup * steps), steps, num_cycles=a.epochs)
else:
    sch = (get_cosine_schedule_with_warmup if a.cosine else get_linear_schedule_with_warmup)(opt, int(a.warmup * steps), steps)
_elrT = torch.zeros(int(masks["fit"].sum()), NC, device=dev_) if a.elr > 0 else None
_snapD, _snapV = [], []
EMA = {k: v.detach().clone().float() for k, v in net.state_dict().items()} if a.ema > 0 else None
def _ema_update():
    """현재 네트워크 가중치로 지수이동평균(EMA) 상태를 갱신한다.
    부동소수점 가중치는 EMA로 누적하고 나머지 상태는 현재 값으로 복사한다."""
    with torch.no_grad():
        for k, v in net.state_dict().items():
            if v.dtype.is_floating_point: EMA[k].mul_(a.ema).add_(v.float(), alpha=1 - a.ema)
            else: EMA[k].copy_(v)
def _swap_ema():
    """현재 네트워크와 EMA 가중치를 서로 맞바꾼다.
    평가나 저장 전후에 호출해 EMA 가중치를 적용한 뒤 학습 가중치를 복구한다."""
    sd = net.state_dict()
    for k in sd:
        tmp = sd[k].detach().clone(); sd[k].copy_(EMA[k].to(sd[k].dtype)); EMA[k].copy_(tmp.float())
def asymmetric_loss(logit, y, gn=4.0, gp=0.0, clip=0.05):
    """쉬운 음성의 기여를 낮추고 확률을 이동시켜 불균형 다중 라벨 손실을 계산한다.
    입력 로짓과 라벨은 [배치, 클래스] 모양이며, gn·gp·clip이 음성 감쇠와 확률 이동을 조절한다."""
    p = torch.sigmoid(logit)
    pn = (p - clip).clamp(min=0)
    lp = y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** gp
    ln = (1 - y) * torch.log((1 - pn).clamp(min=1e-8)) * pn ** gn
    return -(lp + ln).mean()


if a.posw > 0:
    # 희귀 클래스일수록 양성 손실에 가중치를 준다 (macro-F1 은 희귀 클래스도 1/9 을 차지)
    freq = Y[masks["fit"]].mean(0)
    pw = torch.tensor((freq.mean() / np.clip(freq, 1e-6, None)) ** a.posw, dtype=torch.float32).cuda()
    print("pos_weight", np.round(pw.cpu().numpy(), 2), flush=True)
    _bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
elif a.pw:
    # 임계값을 못 쓰는 규칙 대응. 양성 손실에 w 를 주면 모델이 0.5 를 내는 지점이 실제 확률
    # 1/(1+w) 로 옮겨간다. 즉 w=(1-t)/t 로 학습하고 0.5 로 자르면, 보정된 확률을 t 로 자르는 것과 같다.
    pw = torch.tensor([float(x) for x in a.pw.split(",")], dtype=torch.float32).cuda()
    print("pos_weight(직접 지정)", np.round(pw.cpu().numpy(), 2), flush=True)
    _bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
else:
    _bce = torch.nn.BCEWithLogitsLoss()
if a.loss == "bce":
    lossf = _bce
elif a.loss == "smooth":
    # noisy annotations: stop the model fitting hard 0/1 targets it cannot trust
    lossf = lambda logit, y: _bce(logit, y * (1 - a.smooth) + a.smooth / 2)
elif a.loss == "softf1":
    def soft_f1(logit, y):
        """확률로 계산한 클래스별 F1의 평균을 최대화하도록 미분 가능한 손실을 반환한다.
        입력 로짓과 라벨의 모양은 [배치, 클래스]다."""
        # 지표가 macro-F1 인데 BCE 로 학습해왔다. F1 을 미분 가능한 형태로 직접 최적화한다.
        p = torch.sigmoid(logit)
        tp = (p * y).sum(0); fp = (p * (1 - y)).sum(0); fn = ((1 - p) * y).sum(0)
        return 1 - (2 * tp / (2 * tp + fp + fn + 1e-6)).mean()
    lossf = lambda z, y: 0.5 * _bce(z, y) + 0.5 * soft_f1(z, y)
elif a.loss == "softf1m":
    # 배치 8개로 F1 을 재면 오심 양성이 하나도 없는 배치가 많아 신호가 거칠다.
    # 최근 배치들의 tp/fp/fn 을 이동평균으로 들고 있다가 분모·분자에 같이 넣는다.
    # 기울기는 현재 배치로만 흐르고, 누적값은 F1 의 기준점을 안정시키는 역할만 한다.
    _M = {"tp": None, "fp": None, "fn": None}
    def soft_f1m(logit, y, decay=0.98):
        """현재 배치와 누적된 tp·fp·fn으로 클래스별 soft-F1 손실을 계산한다.
        과거 누적값은 그래디언트를 끊고 decay 비율로 갱신해 배치별 변동을 줄인다."""
        p = torch.sigmoid(logit)
        cur = {"tp": (p * y).sum(0), "fp": (p * (1 - y)).sum(0), "fn": ((1 - p) * y).sum(0)}
        tot = {k: v if _M[k] is None else v + _M[k] for k, v in cur.items()}
        f1 = 2 * tot["tp"] / (2 * tot["tp"] + tot["fp"] + tot["fn"] + 1e-6)
        for k, v in cur.items():
            _M[k] = v.detach() if _M[k] is None else decay * _M[k] + v.detach()
        return 1 - f1.mean()
    lossf = lambda z, y: 0.5 * _bce(z, y) + 0.5 * soft_f1m(z, y)
elif a.loss == "focal":
    def focal(z, y, g=2.0):
        """쉬운 예제의 손실 비중을 낮추는 focal 손실을 계산한다.
        z와 y는 각각 [배치, 클래스] 모양의 로짓과 라벨이다."""
        # 쉬운 샘플의 손실을 줄여 애매한 샘플에 학습을 몰아준다
        b = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
        return ((1 - torch.exp(-b)) ** g * b).mean()
    lossf = focal
else:
    lossf = asymmetric_loss


@torch.no_grad()
def infer(m):
    """마스크가 선택한 통화들의 증상별 예측 확률을 계산한다.
    반환 배열은 [선택된 통화 수, 출력 클래스] 모양이며, 평가 뒤 네트워크를 학습 모드로 돌린다."""
    net.eval(); out = []
    for e, _ in DataLoader(DS(m), batch_size=32, collate_fn=collate):
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            out.append(torch.sigmoid(net(**{k: v.to(dev_) for k, v in e.items()})).float().cpu().numpy())
    net.train(); return np.concatenate(out)


def tune(P, Yd):
    """dev 예측에서 클래스별 Macro-F1을 가장 높이는 임계값을 고른다.
    P와 Yd는 [통화, 9] 모양의 확률과 정답이며, 반환값은 증상별 임계값 9개다."""
    grid = np.arange(0.05, 0.96, 0.01)
    return np.array([max(grid, key=lambda t, k=k: macro_f1(Yd[:, k:k + 1].astype(np.int8),
                                                           (P[:, k:k + 1] > t).astype(np.int8))) for k in range(9)])


best = -1
swa, nswa = None, 0
_sam_cache = []
_supq = [None, None]
t0 = time.time()
for ep in range(a.epochs):
    for i, (e, y) in enumerate(tr):
        with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
            ein = {k: v.to(dev_) for k, v in e.items()}
            yb = y.to(dev_)
            if _elrT is not None: _eidx = yb[:, -1].long(); yb = yb[:, :-1]; y = y[:, :-1]
            mix = None
            if a.mixup > 0:
                lam = float(np.random.beta(a.mixup, a.mixup))
                perm = torch.randperm(len(yb), device=dev_)
                mix = (perm, lam); yb = lam * yb + (1 - lam) * yb[perm]
            z1 = net(_mix=mix, **ein)
            loss = lossf(z1, yb)
            if _elrT is not None:
                # ELR (Liu et al. 2020): 과거 예측의 이동평균 t 와 지금 예측 p 가 일치하도록 log(1 - <t,p>) 를 더한다.
                # 초기(잡음 라벨을 아직 못 외운 시기)의 예측을 붙잡아 이후 잡음 라벨 암기를 늦춘다. 이진 다중라벨은 클래스별로 계산.
                pl = torch.sigmoid(z1.float())
                with torch.no_grad(): _elrT[_eidx] = a.elr_beta * _elrT[_eidx] + (1 - a.elr_beta) * pl.detach()
                agree = _elrT[_eidx] * pl + (1 - _elrT[_eidx]) * (1 - pl)
                loss = loss + a.elr * torch.log((1 - agree).clamp(min=1e-4)).mean()
            if a.supcon > 0 and mix is None:
                # 지도 대조 손실(멀티라벨): 증상 집합이 겹치는(Jaccard) 과거 통화 벡터는 당기고 나머지는 민다.
                # 미니배치가 작아 과거 벡터를 큐(detach)에 모아 비교 대상으로 쓴다.
                f = torch.nn.functional.normalize(net._v.float(), dim=1)
                if _supq[0] is not None and len(_supq[0]) >= 64:
                    Qf, Qy = _supq
                    inter = yb @ Qy.T; union = yb.sum(1, keepdim=True) + Qy.sum(1)[None] - inter
                    w = inter / union.clamp(min=1)
                    lp = torch.log_softmax(f @ Qf.T / 0.1, dim=1)
                    ok = w.sum(1) > 0
                    if ok.any(): loss = loss + a.supcon * (-(w * lp).sum(1)[ok] / w.sum(1)[ok]).mean()
                _supq[0] = f.detach() if _supq[0] is None else torch.cat([_supq[0], f.detach()])[-a.supq:]
                _supq[1] = yb.detach() if _supq[1] is None else torch.cat([_supq[1], yb.detach()])[-a.supq:]
            if a.mlm > 0:
                ids = ein['input_ids'].clone(); lab = ids.clone()
                pm = (torch.rand(ids.shape, device=dev_) < 0.15) & (ein['attention_mask'] == 1) & (ids != tok.cls_token_id) & (ids != tok.sep_token_id)
                lab[~pm] = -100; ids[pm] = tok.mask_token_id
                hm = net.enc(input_ids=ids, attention_mask=ein['attention_mask']).last_hidden_state
                lm = torch.nn.functional.cross_entropy(net.lm_head(hm).float().view(-1, net.lm_head.decoder.out_features), lab.view(-1), ignore_index=-100)
                loss = loss + a.mlm * lm
            if a.rdrop > 0:
                # 드롭아웃이 다른 두 경로의 출력을 맞추게 하면 예측이 안정된다
                z2 = net(**ein)
                loss = loss + lossf(z2, y.to(dev_))
                p1, p2 = torch.sigmoid(z1), torch.sigmoid(z2)
                loss = loss + a.rdrop * ((p1 - p2) ** 2).mean()
            loss = loss / a.accum
        loss.backward()
        if a.sam > 0: _sam_cache.append((ein, yb, mix))
        if a.fgm > 0:
            # FGM: 손실이 가장 빨리 커지는 방향으로 단어 임베딩을 살짝 밀고 한 번 더 학습한다.
            # 전사 오류·구어 변형처럼 표면이 조금 달라져도 같은 예측을 내도록 강제한다.
            W = net.enc.get_input_embeddings().weight
            r = a.fgm * W.grad / (W.grad.norm() + 1e-12)
            W.data.add_(r)
            with torch.autocast("cuda", torch.bfloat16, enabled=not a.fp32):
                la = lossf(net(_mix=mix, **ein), yb) / a.accum
            la.backward()
            W.data.sub_(r)
        if (i + 1) % a.accum == 0:
            if a.sam > 0:
                # SAM: 손실이 가장 가파르게 오르는 방향으로 가중치를 rho 만큼 옮긴 지점의 기울기로 갱신한다.
                # 평평한 최소점에 앉게 되어 보지 못한 데이터(test)에서 덜 무너진다 (Foret et al. 2021).
                ps = [p_ for p_ in net.parameters() if p_.grad is not None]
                gn = torch.norm(torch.stack([p_.grad.norm() for p_ in ps])) + 1e-12
                eps = [a.sam * p_.grad / gn for p_ in ps]
                with torch.no_grad():
                    for p_, e_ in zip(ps, eps): p_.add_(e_)
                opt.zero_grad(set_to_none=True)
                for ein2, yb2, mix2 in _sam_cache:
                    with torch.autocast('cuda', torch.bfloat16, enabled=not a.fp32):
                        l2 = lossf(net(_mix=mix2, **ein2), yb2) / a.accum
                    l2.backward()
                with torch.no_grad():
                    for p_, e_ in zip(ps, eps): p_.sub_(e_)
                _sam_cache.clear()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            if EMA is not None: _ema_update()
        if i % 400 == 0:
            print(f"ep{ep} {i}/{len(tr)} loss {loss.item()*a.accum:.4f} {time.time()-t0:.0f}s", flush=True)
    if EMA is not None: _swap_ema()          # EMA 가중치로 평가·저장
    Pd = infer(masks["dev"])[:, :NE]
    Yd = Y[masks["dev"]][:, :NE]
    names = NAMES
    th = np.array([max(np.arange(0.03, 0.97, 0.01),
                       key=lambda t, k=k: macro_f1(Yd[:, k:k+1].astype(np.int8),
                                                   (Pd[:, k:k+1] > t).astype(np.int8))) for k in range(NE)])
    if a.th05:
        th = np.full(NE, 0.5)
    m, f1 = macro_f1(Yd.astype(np.int8), (Pd > th).astype(np.int8), per_class=True)
    if a.snap:
        _snapD.append(Pd); _snapV.append(infer(masks["valid"])[:, :NE])
        Pa = np.mean(_snapD, 0); ma, _ = macro_f1(Yd.astype(np.int8), (Pa > 0.5).astype(np.int8), per_class=True)
        print(f"== ep{ep} 스냅샷 {len(_snapD)}개 평균 dev {ma:.4f}", flush=True)
        np.save(os.path.join(CACHE, f"m3_{a.tag}avg_dev.npy"), Pa); np.save(os.path.join(CACHE, f"m3_{a.tag}avg_valid.npy"), np.mean(_snapV, 0))
    print(f"== ep{ep} dev macro-F1 {m:.4f}  " + " ".join(f"{s}:{v:.3f}" for s, v in zip(names, f1)), flush=True)
    if m > best:
        best = m
        torch.save({"model": a.model, "state": net.state_dict(), "th": th, "symptoms": SYMPTOMS,
                    "maxlen": a.maxlen}, os.path.join(CACHE, f"m3_{a.tag}.pt"))
        np.save(os.path.join(CACHE, f"m3_{a.tag}_dev.npy"), Pd)
        np.save(os.path.join(CACHE, f"m3_{a.tag}_valid.npy"), infer(masks["valid"])[:, :NE])
    if EMA is not None: _swap_ema()          # 학습은 살아있는 가중치로 계속
    if a.swa and ep >= a.epochs - a.swa:
        # 마지막 몇 에폭의 가중치를 평균낸다. 에폭 하나를 고르는 것보다 평평한 최소점에 앉는다.
        sd = {k: v.detach().float().cpu() for k, v in net.state_dict().items()}
        swa = sd if swa is None else {k: swa[k] + sd[k] for k in sd}
        nswa += 1

if nswa > 1:
    ref = net.state_dict()
    net.load_state_dict({k: (v / nswa).to(ref[k].dtype).to(ref[k].device) for k, v in swa.items()})
    Pd = infer(masks["dev"])[:, :NE]
    Yd = Y[masks["dev"]][:, :NE]
    thw = np.array([max(np.arange(0.03, 0.97, 0.01),
                        key=lambda t, k=k: macro_f1(Yd[:, k:k+1].astype(np.int8),
                                                    (Pd[:, k:k+1] > t).astype(np.int8))) for k in range(NE)])
    mw, _ = macro_f1(Yd.astype(np.int8), (Pd > thw).astype(np.int8), per_class=True)
    print(f"== SWA({nswa} 에폭 평균) dev macro-F1 {mw:.4f}  vs 단일 최고 {best:.4f}", flush=True)
    if mw > best:
        best = mw
        torch.save({"model": a.model, "state": net.state_dict(), "th": thw, "symptoms": SYMPTOMS,
                    "maxlen": a.maxlen}, os.path.join(CACHE, f"m3_{a.tag}.pt"))
        np.save(os.path.join(CACHE, f"m3_{a.tag}_dev.npy"), Pd)
        np.save(os.path.join(CACHE, f"m3_{a.tag}_valid.npy"), infer(masks["valid"])[:, :NE])

Pv = np.load(os.path.join(CACHE, f"m3_{a.tag}_valid.npy"))
th = torch.load(os.path.join(CACHE, f"m3_{a.tag}.pt"), weights_only=False)["th"]
mv, f1v = macro_f1(Y[masks["valid"]][:, :NE].astype(np.int8), (Pv > th).astype(np.int8), per_class=True)
print(f"BEST dev {best:.4f} | valid {mv:.4f}  " + " ".join(f"{s}:{v:.3f}" for s, v in zip(NAMES, f1v)))
if a.snap:
    Pa = np.load(os.path.join(CACHE, f"m3_{a.tag}avg_valid.npy")); Pad = np.load(os.path.join(CACHE, f"m3_{a.tag}avg_dev.npy"))
    mad, _ = macro_f1(Y[masks["dev"]][:, :NE].astype(np.int8), (Pad > 0.5).astype(np.int8), per_class=True)
    mav, _ = macro_f1(Y[masks["valid"]][:, :NE].astype(np.int8), (Pa > 0.5).astype(np.int8), per_class=True)
    print(f"SNAP({len(_snapV)} 에폭 예측 평균) dev {mad:.4f} | valid {mav:.4f}")
