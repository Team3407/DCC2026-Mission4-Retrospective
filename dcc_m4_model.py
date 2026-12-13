"""DCC 2026 Mission 4-2 제출 모델 코드 — 앞단 3모델 + 생존분석 + 정지 분류기의 스트리밍 추론.

inference.py의 Predictor가 4-2에서 이 모듈을 불러 쓴다(4-1은 model.py). 입력은 발화 텍스트(utt.text)뿐이다.
speaker·시각·음성·발화 순번 외 정보는 쓰지 않고, 대화 전체 길이는 알 수도 쓸 수도 없다.

구성 (학습 코드: 학습 기록/4-2/code/dcc_m4_pipeline.py — 아래 구조·전처리는 그 파일의 학습·확률 추출과 같다)
  F1  KLUE RoBERTa-large [CLS] 분류기 : 지금까지 발화를 공백으로 이어 앞 512토큰 → 9증상 확률
  F2  KLUE RoBERTa-large 블록 인과 + LAAT : [CLS] + 발화 토큰(앞 512) → 마지막 발화 끝 위치 확률
  F3b Qwen3-1.7B-Base bf16 + LoRA     : 지시문 + 발화별 줄바꿈(통화 1,024토큰) → 마지막 발화 끝 hidden → 9증상
  결합 p = .5·F1 + .2·F2 + .3·F3b (확률 평균). 증상 판정은 p ≥ .5 고정(증상별 문턱·top-1 채움 없음)
  AUX Qwen3-8B-Base NF4 + LoRA 생존분석 2-seed → 정지 특징 20열 (4-2만)
  정지 HGB 6개 평균 P(지금 멈춤이 이득) ≥ .5이고 5번째 발화 이후면 멈춤 (4-2만)
모든 신경망은 GPU에서만 돈다(4비트 8B 포함). 체크포인트 파일 하나에 학습 가중치와 Qwen 본체가 모두 들어 있다
(8B는 학습과 같은 설정으로 미리 NF4 변환해 넣은 것).
RTX 4080 SUPER(16GB)에서 실행.

수치 일치: 학습 때 확률을 float16 파일로 저장해 결합·정지에 썼으므로, 여기서도 같은 지점에서 float16으로 반올림한다.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]   # 템플릿 SYMPTOM_CLASSES와 같은 순서
S9_F2 = ["열상", "복통", "어지러움", "호흡곤란", "고열", "구토", "전신쇠약", "두통", "오심"]    # F2 학습 때 출력 열 순서
F2_TO_STD = [S9_F2.index(s) for s in SYMPTOMS]
# AUX '언급됨' 특징용 키워드(학습 목표와 같은 사전). 그 시점까지 받은 텍스트에만 적용한다.
KW = {"고열": r"열이|열나|열 나|열도|고열|미열|체온|뜨거", "구토": r"토하|토를|토했|토해|구토|게우|오바이트", "두통": r"머리|두통",
      "복통": r"배가|배를|배 아|복통|명치|아랫배|윗배", "어지러움": r"어지|어질|빙빙", "열상": r"찢|베였|베인|피가|피 나|출혈|상처",
      "오심": r"메스|울렁|속이 안 좋|토할 것|미식|구역", "전신쇠약": r"기운|힘이 없|힘없|못 일어|축 처|처져|기력", "호흡곤란": r"숨|호흡|헉헉"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg):
    print(f"[dcc_m4] {msg}", file=sys.stderr, flush=True)


def f16(x):
    """학습 때 확률 파일(float16) 저장·로드와 같은 반올림."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32).astype(np.float64)


# =========================================================================== 모델 구조 (학습 코드와 같음)
class F1Model(nn.Module):
    """RoBERTa [CLS] → Dropout → Linear(9). pooler 없음."""

    def __init__(self, config):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_config(config, add_pooling_layer=False, attn_implementation="sdpa")
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 9)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(h[:, 0]))


class F2Model(nn.Module):
    """블록 인과 마스크(토큰은 자기·이전 발화만 봄) + 증상별 인과 LAAT 헤드."""

    def __init__(self, config, att_dim):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_config(config, attn_implementation="sdpa")
        d = config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.W = nn.Linear(d, att_dim, bias=False)
        self.U = nn.Linear(att_dim, 9, bias=False)
        self.out_w = nn.Parameter(torch.empty(9, d))
        self.out_b = nn.Parameter(torch.zeros(9))

    def forward(self, ids, seg, valid, ends):
        allow = (seg[:, None, :] <= seg[:, :, None]) & valid[:, None, :]
        mask4d = torch.zeros(allow.shape, dtype=torch.float32, device=ids.device).masked_fill(
            ~allow, torch.finfo(torch.float32).min)[:, None]
        h = self.drop(self.enc(input_ids=ids, attention_mask=mask4d).last_hidden_state).float()
        s = self.U(torch.tanh(self.W(h))).transpose(1, 2)
        upto = (torch.arange(ids.shape[1], device=ids.device)[None, None, :] <= ends[:, :, None]) & valid[:, None, :]
        att = torch.softmax(s[:, None].masked_fill(~upto[:, :, None, :], float("-inf")), -1)
        v = torch.einsum("btkl,bld->btkd", att, h)
        return (v * self.out_w).sum(-1) + self.out_b


# =========================================================================== 적재
def unpack_tokenizer(blob: bytes, name: str):
    """번들에 넣어 둔 토크나이저 파일(tar)을 임시 폴더에 풀어 적재."""
    from transformers import AutoTokenizer
    d = Path(tempfile.mkdtemp(prefix=f"dcc_m4_{name}_"))
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(d, filter="data")
    tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    tok.padding_side = tok.truncation_side = "right"
    return tok


def resolve_base(info: dict, models_dir: str) -> str:
    """체크포인트에 함께 묶인 공개 사전학습 모델(Qwen) 폴더. 외부 경로·네트워크는 쓰지 않는다."""
    path = Path(models_dir) / info["dir"]
    if not (path / "config.json").is_file():
        raise SystemExit(f"[error] 체크포인트 안에 {info['dir']}가 없습니다(체크포인트 파일 확인).")
    return str(path)


def load_lora(base, adapters: dict, first: str):
    """Qwen 본체에 LoRA(들)를 붙인다. adapters = {이름: (adapter_config dict, state_dict)}."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    net = None
    for name, (cfg, state) in adapters.items():
        lc = LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=LORA_TARGETS)
        if net is None:
            net = get_peft_model(base, lc, adapter_name=name)
        else:
            net.add_adapter(name, lc)
        res = set_peft_model_state_dict(net, state, adapter_name=name)
        assert not getattr(res, "unexpected_keys", []), res.unexpected_keys
    net.set_adapter(first)
    return net.eval()


# =========================================================================== 스트리밍 엔진
class Engine:
    """한 통화의 발화를 하나씩 받아 결합 확률(과 4-2면 정지 여부)을 낸다."""

    def __init__(self, bundle: dict, device: str, with_halt: bool):
        from transformers import AutoConfig, AutoModel
        self.dev, self.with_halt = device, with_halt
        self.w = bundle["mix_weights"]                     # (F1, F2, F3b) = (.5, .2, .3)
        torch.zeros(1, device=device)                      # 주 스레드에서 CUDA 먼저 초기화(부분 GPU 환경 대비)

        # F1·F2: KLUE 구조 + 학습된 전체 가중치(번들) — 공개 KLUE 가중치는 필요 없음
        self.ktok = unpack_tokenizer(bundle["klue_tokenizer"], "klue")
        c1 = dict(bundle["f1"]["config"])
        self.f1 = F1Model(AutoConfig.for_model(c1.pop("model_type"), **c1))
        self.f1.load_state_dict(bundle["f1"]["state"], strict=True)
        self.f1.to(device).eval()
        self.f1_max = int(bundle["f1"]["max_length"])
        c2 = dict(bundle["f2"]["config"])
        self.f2 = F2Model(AutoConfig.for_model(c2.pop("model_type"), **c2), bundle["f2"]["att_dim"])
        self.f2.load_state_dict(bundle["f2"]["state"], strict=True)
        self.f2.to(device).eval()
        self.f2_max = int(bundle["f2"]["maxlen"])

        # F3b: Qwen3-1.7B-Base bf16 + LoRA
        f3 = bundle["f3"]
        path = resolve_base(f3["base"], bundle["_models_dir"])
        self.qtok = unpack_tokenizer(bundle["qwen_tokenizer"], "qwen")
        base = AutoModel.from_pretrained(path, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True)
        self.f3 = load_lora(base, {"f3": (f3["lora_config"], f3["lora_state"])}, "f3")
        self.f3_head = nn.Linear(base.config.hidden_size, 9).to(device)
        self.f3_head.load_state_dict(f3["head"])
        self.f3_prompt = self.qtok(f3["prompt"], add_special_tokens=False)["input_ids"] if f3["prompt"] else []
        self.f3_sep, self.f3_cap = f3["sep"], len(self.f3_prompt) + int(f3["maxlen"])
        log(f"F1·F2·F3b 적재 (F3b 본체 {path})")

        if with_halt:
            # AUX: Qwen3-8B-Base 4비트 NF4(학습과 같은 양자화) + LoRA seed 0·1 (본체 하나에 어댑터 둘)
            from peft import prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig
            ax = bundle["aux"]
            pre = Path(bundle["_models_dir"]) / (ax["base"]["dir"] + "-nf4")
            if (pre / "config.json").is_file():
                # 체크포인트에 미리 NF4로 변환해 넣은 본체(아래 실행 시 양자화와 비트 단위 같음) — 양자화 설정은 config.json에 있다
                path8 = str(pre)
                b8 = AutoModel.from_pretrained(path8, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True)
            else:
                path8 = resolve_base(ax["base"], bundle["_models_dir"])
                bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                         bnb_4bit_use_double_quant=True)
                b8 = AutoModel.from_pretrained(path8, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": device},
                                               local_files_only=True)
            b8 = prepare_model_for_kbit_training(b8, use_gradient_checkpointing=False)   # 학습·추출 때와 같은 정밀도 설정
            self.aux_names = [f"s{i}" for i in range(len(ax["seeds"]))]
            self.aux = load_lora(b8, {n: (s["lora_config"], s["lora_state"]) for n, s in zip(self.aux_names, ax["seeds"], strict=True)},
                                 self.aux_names[0])
            self.aux_heads = []
            for s in ax["seeds"]:
                h = nn.Linear(b8.config.hidden_size, 46).to(device)
                h.load_state_dict(s["head"])
                self.aux_heads.append(h.eval())
            self.aux_cap = int(ax["maxlen"])
            self.halt_models = bundle["halt"]["models"]
            assert bundle["halt"]["n_features"] == 99
            log(f"AUX(8B, 어댑터 {len(self.aux_names)}개)·정지 분류기(HGB {len(self.halt_models)}개) 적재 (AUX 본체 {path8})")
        self.reset()

    # ------------------------------------------------------------------ 통화 시작
    def reset(self):
        self.texts = []                                   # 지금까지 받은 발화 텍스트
        self.f1_last = None                               # (입력 토큰, 확률) — 512토큰이 차면 입력이 더 바뀌지 않음
        self.f2_ids, self.f2_seg, self.f2_ends, self.f2_last = [self.ktok.cls_token_id], [0], [], None
        self.f3_cache, self.f3_len, self.f3_last = None, 0, None
        if self.with_halt:
            self.aux_cache = [None] * len(self.aux_names)
            self.aux_len, self.aux_last = [0] * len(self.aux_names), [None] * len(self.aux_names)
            self.said = np.zeros(9, bool)                 # 증상 키워드가 지금까지 언급됐나
            self.P, self.A = [], []                       # 시점별 결합 확률·AUX 20열(정지 특징 이력)
            self.run, self.cmax = 0, -np.inf

    # ------------------------------------------------------------------ 구성원
    @torch.no_grad()
    def _f1(self):
        text = " ".join(str(t).strip() for t in self.texts if str(t).strip())
        ids = self.ktok.encode(text, truncation=True, max_length=self.f1_max)
        if self.f1_last is None or self.f1_last[0] != ids:
            x = torch.tensor([ids], device=self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.startswith("cuda")):
                z = self.f1(x, torch.ones_like(x))
            self.f1_last = (ids, torch.sigmoid(z.float())[0].cpu().numpy())
        return self.f1_last[1]

    @torch.no_grad()
    def _f2(self, text):
        t = len(self.texts)
        toks = self.ktok(text, add_special_tokens=False)["input_ids"]
        take = toks[:max(0, self.f2_max - len(self.f2_ids))]
        self.f2_ids += take
        self.f2_seg += [t] * len(take)
        self.f2_ends.append(len(self.f2_ids) - 1)
        if take or self.f2_last is None:                  # 새 토큰이 없으면(512 초과) 직전 위치 값 그대로 = 학습 추출과 같음
            dev = self.dev
            ids = torch.tensor([self.f2_ids], device=dev)
            g = dict(ids=ids, seg=torch.tensor([self.f2_seg], device=dev), valid=torch.ones_like(ids, dtype=torch.bool),
                     ends=torch.tensor([self.f2_ends], device=dev))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                z = self.f2(**g)
            self.f2_last = torch.sigmoid(z.float())[0, -1].cpu().numpy()[F2_TO_STD]
        return self.f2_last

    def _decoder_step(self, net, cache, cur_len, new_ids, cap):
        """KV 캐시로 새 토큰만 넣고 마지막 위치 hidden을 돌려준다(통화 토큰 한도 cap까지)."""
        take = new_ids[:max(0, cap - cur_len)]
        if not take:
            return cache, cur_len, None
        out = net(input_ids=torch.tensor([take], device=self.dev), past_key_values=cache, use_cache=True)
        return out.past_key_values, cur_len + len(take), out.last_hidden_state[0, -1]

    @torch.no_grad()
    def _f3(self, text):
        new = self.qtok(self.f3_sep + text, add_special_tokens=False)["input_ids"] or [self.qtok.eos_token_id]
        if self.f3_len == 0 and self.f3_prompt:
            new = self.f3_prompt + new                     # 통화 첫 발화: 지시문과 함께
        self.f3_cache, self.f3_len, h = self._decoder_step(self.f3, self.f3_cache, self.f3_len, new, self.f3_cap)
        if h is not None:
            self.f3_last = torch.sigmoid(self.f3_head(h.float())).cpu().numpy()
        return self.f3_last

    @torch.no_grad()
    def _aux(self, text):
        new = self.qtok(" " + text, add_special_tokens=False)["input_ids"] or [self.qtok.eos_token_id]
        rows = []
        for i, name in enumerate(self.aux_names):
            self.aux.set_adapter(name)
            self.aux_cache[i], self.aux_len[i], h = self._decoder_step(self.aux, self.aux_cache[i], self.aux_len[i], new, self.aux_cap)
            if h is not None:
                P = torch.sigmoid(self.aux_heads[i](h.float())).cpu().numpy().astype(np.float32)
                hz = P[10:].reshape(9, 4)
                p5 = 1 - (1 - hz[:, 0]) * (1 - hz[:, 1])                  # 향후 5발화 안 첫 언급 확률
                q = P[:9] * ~self.said * p5
                self.aux_last[i] = np.concatenate([P[9:10], p5, q, [np.prod(1 - q)]]).astype(np.float32)
            rows.append(self.aux_last[i].astype(np.float64))
        return np.mean(rows, 0)                                           # seed 평균(float64)

    # ------------------------------------------------------------------ 한 발화
    def step(self, text: str):
        """발화 하나를 더 받는다. 반환: (결합 확률 p[9], 정지 여부)."""
        text = str(text)
        self.texts.append(text)
        p1, p2, p3 = f16(self._f1()), f16(self._f2(text)), f16(self._f3(text))
        p = f16(0 + self.w[0] * p1 + self.w[1] * p2 + self.w[2] * p3)
        if not self.with_halt:
            return p, False
        for k, s in enumerate(SYMPTOMS):
            self.said[k] |= re.search(KW[s], text) is not None
        a = self._aux(text)
        stop = self._halt(p, a)
        return p, stop

    def _halt(self, p, a):
        """정지 특징 99열(학습 halt_features와 같은 식, 그 시점까지만) → HGB 평균 P ≥ .5이고 t ≥ 5면 정지."""
        t = len(self.texts)

        def top1(x):
            on = x >= 0.5
            if not on.any():
                on[x.argmax()] = True
            return on
        prev1 = self.P[-1] if self.P else p
        prev3 = self.P[-3] if len(self.P) >= 3 else (self.P[0] if self.P else p)
        self.run = self.run + 1 if (t > 1 and (top1(p) == top1(prev1)).all()) else 0
        self.cmax = max(self.cmax, p.max())
        aprev = self.A[-1] if self.A else a
        self.P.append(p)
        self.A.append(a)
        A = np.array(self.A)
        ps = np.sort(p)
        x = np.concatenate([p, [ps[-1], ps[-2], (p >= 0.5).sum(), np.abs(p - 0.5).min(), t, np.log(t), self.run,
                                np.abs(p - prev1).max(), np.abs(p - prev3).max(), self.cmax],
                            a, A.min(0), A.max(0), a - aprev])[None]
        if t < 5:
            return False
        score = np.mean([m.predict_proba(x)[:, 1] - 0.5 for m in self.halt_models])
        return bool(score >= 0.0)


def decide(p) -> list:
    """증상 판정: p ≥ .5 (빈 예측은 그대로 둔다)."""
    return [s for s, v in zip(SYMPTOMS, p, strict=True) if v >= 0.5]


def _cache_dir(ckpt: Path) -> Path:
    """체크포인트를 풀어 둘 폴더: $DCC_M4_CACHE → 체크포인트 옆 → 임시 폴더 (처음 한 번만 풀고 이후 재사용)."""
    for root in (os.environ.get("DCC_M4_CACHE"), str(ckpt.parent), tempfile.gettempdir()):
        if root and os.access(root, os.W_OK):
            return Path(root) / f".{ckpt.name}.unpacked"
    raise SystemExit("[error] 체크포인트를 풀 쓰기 가능한 폴더가 없습니다(DCC_M4_CACHE 지정).")


def load_bundle(ckpt_path: str) -> dict:
    """제출 체크포인트 파일 하나(무압축 tar)를 연다.
    안: bundle.pt(학습 가중치 전부·정지 분류기·토크나이저) + models/(Qwen3-1.7B-Base 원본, Qwen3-8B-Base NF4 변환본).
    Qwen은 원본 폴더 형태가 있어야 적재되므로 처음 실행 때 캐시 폴더에 풀고, 크기 기록이 같으면 다시 풀지 않는다."""
    ckpt = Path(ckpt_path).resolve()
    if not tarfile.is_tarfile(ckpt):
        raise SystemExit(f"[error] 제출 체크포인트 형식이 아닙니다: {ckpt}")
    cache = _cache_dir(ckpt)
    mark = cache / "UNPACKED.json"
    with tarfile.open(ckpt) as t:
        members = [m for m in t.getmembers() if m.isfile()]
        sig = {"size": ckpt.stat().st_size, "files": {m.name: m.size for m in members}}
        if not (mark.is_file() and json.loads(mark.read_text()) == sig):
            log(f"체크포인트를 {cache}에 풉니다(처음 한 번, 약 {sum(m.size for m in members) / 2**30:.1f} GiB)")
            cache.mkdir(parents=True, exist_ok=True)
            t.extractall(cache, members=members, filter="data")
            mark.write_text(json.dumps(sig))
    b = torch.load(cache / "bundle.pt", map_location="cpu", weights_only=False, mmap=True)   # 정지 분류기(sklearn) 포함 → pickle
    assert b.get("format") == "dcc_m4_submit_v2", f"제출 체크포인트 형식이 아닙니다: {ckpt}"
    b["_models_dir"] = str(cache / "models")
    log(f"체크포인트 {ckpt.name} ({b.get('name')}, 만든 시각 {b.get('created')})")
    return b
