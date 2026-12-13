"""Team Qwen stream recipe pipelines (train_qwen_cls.py), registered in the ledger.

--arch xattn (audio):  A masked reconstruction (1 ep) -> B + 0.1 contrastive (1 ep) -> Qwen3-8B Jaccard recipe (2 ep)
                       with the audio injection of rx_align_accum_jacc; compared with the team text model of the seed.
--arch xattn --no_audio: the Qwen3-8B Jaccard recipe alone, same code and seed.
--arch omni:           the recipe of the best single model (Qwen3-14B Jaccard stream) on the Qwen3-Omni-30B-A3B
                       thinker reading each utterance's audio tokens; compared with that best single model.
--arch qwen35:         the --arch omni run with the model swapped for a Qwen3.5-family text decoder (Qwen3.8-27B)
                       reading the transcript only; compared with the same best single model. Run it with the
                       transformers >= 5 environment (qwen3_5); --max_tokens only sets forward packing.

    CUDA_VISIBLE_DEVICES=0 python run_qwen_xattn.py --run_name qx_s1 --seed 1
    CUDA_VISIBLE_DEVICES=0 python run_qwen_xattn.py --run_name qomni_jacc --arch omni --seed 0 --issue 22
    CUDA_VISIBLE_DEVICES=0 python run_qwen_xattn.py --run_name q38_text_s0 --arch qwen35 --seed 0 --issue <n>
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from pipeline_ledger import register_strict

TEXT_REFERENCE = {  # team text model of the same recipe and seed, and its registered strict CSV
    0: ("261107-baeksuenang-qwen8b-jaccfull", "extra_q8f_p05.csv.gz"),
    1: ("261108-baeksuenang-qwen8b-jaccfull-s1", "extra_q8s1_p05.csv.gz"),
}
BEST_SINGLE = ("261109-baeksuenang-qwen14b-jacc", "extra_q14_p05.csv.gz")  # Qwen3-14B-Base Jaccard stream

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_name", required=True)
    p.add_argument("--arch", default="xattn", choices=["xattn", "omni", "qwen35"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--no_audio", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max_tokens", type=int, default=None, help="omni/qwen35: padded tokens per packed forward")
    p.add_argument("--ledger", default="/tmp/dcc-m4-ledger")
    p.add_argument("--issue", type=int, default=21)
    args = p.parse_args()
    if args.arch == "xattn" and args.seed not in TEXT_REFERENCE:
        raise ValueError(f"--arch xattn compares with a team text seed in {sorted(TEXT_REFERENCE)}")
    if args.arch != "xattn" and args.no_audio:
        raise ValueError("--no_audio applies to --arch xattn only")
    if args.arch == "xattn" and args.max_tokens is not None:
        raise ValueError("--max_tokens applies to --arch omni/qwen35 only")
    root = Path(__file__).resolve().parent
    out = root / "output" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "pipeline.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"config": vars(args), "completed": []}
    if state["config"] != vars(args):
        raise ValueError("saved pipeline configuration differs; use a new run name")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "all")

    def save():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        os.replace(tmp, state_path)

    def announce(body):
        subprocess.run(["gh", "issue", "comment", str(args.issue), "--repo", "<ledger-repo>",
                        "--body", body], check=True)

    def stage(name, command):
        if name in state["completed"]:
            print(f"[pipeline] already complete: {name}", flush=True)
            return
        state.update(stage=name, status="running")
        state.setdefault("code_refs", {})[name] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        save()
        print("[pipeline]", name, " ".join(map(str, command)), flush=True)
        announce(f"`{args.run_name}` {name} 시작. GPU={gpu}.")
        subprocess.run(list(map(str, command)), cwd=root, check=True)
        state["completed"].append(name)
        save()
        announce(f"`{args.run_name}` {name} 완료.")

    try:
        py = sys.executable
        cls = [py, "train_qwen_cls.py", "--run_name", args.run_name, "--seed", args.seed,
               "--num_workers", args.workers, "--resume"]
        if args.arch in ("omni", "qwen35"):
            cls += ["--arch", args.arch]
            if args.max_tokens is not None:
                cls += ["--max_tokens", args.max_tokens]
        elif args.no_audio:
            cls.append("--no_audio")
            a, b = args.run_name + "_adapt", args.run_name + "_align"
            common = ["--arch", "qwen", "--aut_lora", 16, "--lr", 5e-5, "--audio_lr", 1e-5, "--new_lr", 1e-4,
                      "--epochs", 1, "--num_workers", args.workers, "--seed", 0, "--resume"]
            stage("adapt", [py, "train_adapt.py", "--run_name", a, "--bs", 4, "--accum", 4, *common])
            stage("align", [py, "train_adapt.py", "--run_name", b, "--bs", 8, "--accum", 2,
                            "--init_adaptation", root / "data/ckpt" / a / "best.pt", "--contrastive_weight", 0.1,
                            "--contrastive_temperature", 0.07, "--epoch_offset", 1, *common])
            cls += ["--adapt_init", root / "output" / b / "classifier.pt"]
        stage("classify", cls)
        if "ledger" not in state["completed"]:
            run_dir = root / "output" / args.run_name
            report = json.loads((run_dir / "eval_report.json").read_text())
            exp_id = state.setdefault("exp_id", datetime.now().strftime("%y%m%d") + "-dev-jake-kim-"
                                      + args.run_name.replace("_", "-"))
            save()
            ref_id, ref_csv = BEST_SINGLE if args.arch != "xattn" else TEXT_REFERENCE[args.seed]
            if args.arch == "omni":
                title = f"Qwen3-Omni-30B-A3B thinker + 최고 단일(Qwen3-14B Jaccard 스트리밍) 레시피 (seed {args.seed})"
                model = ("Qwen3-Omni-30B-A3B-Instruct thinker NF4 + attention LoRA r16, 발화마다 AuT 음성 token+전사, "
                         "발화 끝 hidden->Linear(2048,9)")
                hypothesis = "최고 단일 모델의 Jaccard 스트리밍 레시피를 음성 입력 Omni에 적용하면 준수 점수가 오른다"
                notes = ("팀 m4_llm_stream.py 레시피: LoRA r16/alpha32/dropout.05 lr1e-4, head lr1e-3(N(0,.01) 초기화), wd0, "
                         "warmup3%+linear, 통화1개 forward accum8, clip1, 0.3BCE(pw=((1-pi)/pi)^.5)+softJaccard, 2ep, "
                         "python random 통화 순서, 전사 1024 token cap(음성 token 별도), 화자표시·system prompt 없음, "
                         "에폭 dev strict 선택. Omni 차이: 모든 층이 128-expert MoE라 LoRA는 attention q/k/v/o만, "
                         "비양자화 모듈 bf16(prepare_model_for_kbit_training 미사용), AuT 고정·발화별 window.")
            elif args.arch == "qwen35":
                title = (f"Qwen3.8-27B 텍스트만 + Omni 실행 레시피(최고 단일 Qwen3-14B Jaccard 스트리밍) "
                         f"(seed {args.seed})")
                model = ("Qwen/Qwen3.8-27B 언어모델 NF4 + LoRA r16(full attention q/k/v/o, Gated DeltaNet "
                         "in_proj_qkv/in_proj_z/out_proj), 발화마다 전사만, 발화 끝 hidden->Linear(5120,9)")
                hypothesis = ("Omni 실행 레시피에서 모델만 40GiB에 적재 가능한 가장 큰 Qwen3.5 계열 텍스트 모델로 바꾸고 "
                              "음성을 빼면 준수 점수가 오른다")
                notes = ("Omni(qomni_jacc) 실행과 같은 레시피: LoRA r16/alpha32/dropout.05 lr1e-4, head lr1e-3(N(0,.01), "
                         "bias 0), wd0, warmup3%+linear, update당 8통화 packed forward, accum8, clip1, "
                         "0.3BCE(pw=((1-pi)/pi)^.5)+softJaccard, 2ep, python random 통화 순서, 전사 1024 token cap, "
                         "화자표시·system prompt 없음, 비양자화 모듈 bf16(prepare_model_for_kbit_training 미사용), "
                         "에폭 dev strict 선택. 차이: 모델 Qwen3.8-27B(rev 37561816) 언어모델만(vision tower·lm_head 제거), "
                         "음성 입력 없음, 3/4층이 Gated DeltaNet이라 LoRA 대상에 그 token-mixing projection 포함, "
                         "transformers 5.23.0 + flash-linear-attention 0.6.0. "
                         "후보 Qwen3.6-35B-A3B는 expert가 3D 텐서라 NF4가 안 되어 61.6GiB로 40GiB 할당 초과. "
                         f"packed forward max_tokens={args.max_tokens or 12288}.")
            elif args.no_audio:
                title = f"Qwen3-8B Jaccard 스트리밍 텍스트 대조군 재현 (seed {args.seed}, 같은 코드)"
                model = "Qwen3-8B-Base NF4+LoRA r16, 1024토큰, 발화 끝 hidden->Linear(9), 텍스트만"
                hypothesis = "같은 코드로 팀 Qwen3-8B Jaccard 텍스트 모델을 재현하면 음성판과 같은 조건의 대조군이 된다"
                notes = ("팀 m4_llm_stream.py 레시피 이식: NF4+LoRA r16(q,k,v,o,gate,up,down) lr1e-4, head lr1e-3, wd0, "
                         "warmup3%, accum8(통화1개씩), 0.3BCE(pw=((1-pi)/pi)^.5)+softJaccard, 2ep, 에폭 dev strict 선택. "
                         "음성 없음.")
            else:
                title = f"Qwen3-8B Jaccard 스트리밍 + AuT LoRA cross-attention 18/24/30 (rx_align 방식, seed {args.seed})"
                model = "Qwen3-8B-Base NF4+LoRA r16 + Qwen3-Omni AuT LoRA r16 + shared adapter + CA 3블록, 발화 끝 hidden->Linear(9)"
                hypothesis = "최고 음성 결합 방식(rx_align_accum_jacc)을 최고 단일 텍스트 모델에 주입하면 준수 점수가 오른다"
                notes = ("음성: 원본 AuT bf16+LoRA r16, 공유 Linear2048->4096+LN, 발화내 frame 위치 embedding(0초기화), "
                         "CA(32head, FFN12288, 출력 0초기화) Qwen 36층 중 18/24/30 뒤, block-causal full(발화u 토큰<-발화1..u 음성). "
                         "사전학습: A 단일발화 text/audio/both 40/40/20 마스킹, 다음토큰 위치에서 masked token CE(원본 lm_head 고정)"
                         "+teacher cosine 복원 1ep(bs4x4), B A best에서 +0.1 InfoNCE(층18 출력 text vs student audio) 1ep(bs8x2). "
                         "text LoRA lr5e-5, AuT LoRA 1e-5, 새 모듈 1e-4. 분류: 팀 Qwen Jaccard 레시피 그대로, 음성 모듈은 LoRA "
                         "그룹 lr1e-4, 2ep, 에폭 dev strict 선택.")
            paired = register_strict(
                root=root, ledger=Path(args.ledger), run_dir=run_dir, exp_id=exp_id, reference_id=ref_id,
                reference_csv=ref_csv, title=title, model=model, hypothesis=hypothesis,
                notes=notes + f" 선택 epoch {report['selected_epoch']}, dev by epoch {json.dumps(report['dev_by_epoch'])}.",
                code_ref="Team3407/jinsuMission4@" + state["code_refs"]["classify"])
            state["completed"].append("ledger")
            save()
            alone = report["alone"]
            announce(f"`{args.run_name}` 평가/ledger등록 `{exp_id}` 완료. strict4-1={alone['41_p05']:.6f}, "
                     f"4-2={alone['42_conf05']['score']:.6f}, 같은 seed 팀 텍스트 `{ref_id}` 대비 {json.dumps(paired)}.")
        state["status"] = "done"
        save()
        print(json.dumps({"done": True, "run": args.run_name, "exp_id": state["exp_id"]}), flush=True)
    except Exception:
        state.update(status="failed", error=traceback.format_exc())
        save()
        announce(f"`{args.run_name}` stage={state.get('stage')} 실패.\n```\n{state['error'][-5000:]}\n```")
        raise


if __name__ == "__main__":
    main()
