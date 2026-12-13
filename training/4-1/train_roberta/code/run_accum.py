"""Two-stage single-model accum/Jaccard recipe from our audio-text adaptation.

GPU0: run_accum.py --run_name rx_adapt_accum
GPU1: run_accum.py --run_name rx_align_accum --enhanced_pretrain
8 kHz input:  run_accum.py --run_name rx_nb_accum --enhanced_pretrain --aut_input narrowband
              (reruns the whole rx_align_accum_jacc lineage — masked adaptation, + contrastive, BCE, Jaccard — with
              0–4 kHz log-mels of the telephone signal and a trainable AuT front end)
Audio only:   run_accum.py --run_name ao_accum --audio_only
              (no text: AuT LoRA + frame Transformer + accum head, same BCE -> Jaccard stages, no pretraining)
Public RoBERTa: run_accum.py --run_name rx_public_acd --public_backbone /pinned/klue-roberta-large
               (fresh masked reconstruction A -> BCE C -> Jaccard D; no Mission3 weights or contrastive B)
No Validation is read until both supervised stages have selected checkpoints on dev.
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


# Strict-paired reference: the winning single model's registered strict CSV, not its fallback standard column.
REFERENCE = '261106-baeksuenang-accum-jacc-ft'
REFERENCE_CSV = 'extra_accj_p05.csv.gz'
# Variants of rx_align_accum_jacc (8 kHz input, audio only) are paired with it.
RX_ALIGN = '261107-dev-jake-kim-rx-align-accum-jacc'
RX_ALIGN_CSV = 'extra_41_p05.csv.gz'
# Extra audio paths for the rx_align classification stages, one line of fusion work each (README of fusion.py).
VARIANTS = {
    'none': {'args': [], 'bce_args': []},
    'gb': {'args': ['--audio_aux_w', .5], 'bce_args': [],
           'title': 'Gradient Blending식 음성 보조 head',
           'model': '음성 전용 accum512 보조 head(CA memory 위, loss 0.5배, 예측에는 미사용)',
           'hypothesis': '음성 경로에 자체 증상 loss를 주면 텍스트가 이득을 독점하지 않고 음성 표현이 더 학습된다',
           'notes': 'Wang et al. CVPR2020 Gradient Blending의 고정 가중 버전: L = L_fused + 0.5 L_audio.'},
    'misa': {'args': ['--audio_private', '--private_diff_w', .3], 'bce_args': [],
             'title': 'MISA식 음성 전용 late-fusion head + 직교 loss',
             'model': '원 AuT frame -> 전용 Linear2048->1024+LN -> accum512, logit을 텍스트 head에 더함 + difference loss 0.3',
             'hypothesis': '텍스트와 겹치지 않는 음성 고유 표현을 분류기에 직접 넘기면 음성이 더 쓰인다',
             'notes': 'Hazarika et al. ACM MM2020 MISA의 private 표현과 difference loss(텍스트 latent와 음성 latent 직교).'},
    'misa_ogm': {'args': ['--audio_private', '--private_diff_w', .3], 'bce_args': ['--ogm_alpha', .5],
                 'title': 'MISA식 음성 head + OGM-GE',
                 'model': 'misa 구성 + BCE 단계 OGM-GE(alpha 0.5, 양성 증상 확률 비로 텍스트/음성 gradient 조정 + GE noise)',
                 'hypothesis': '우세한 텍스트 경로의 gradient를 줄이면 음성 경로가 덜 억눌려 결합이 개선된다',
                 'notes': 'Peng et al. CVPR2022 OGM-GE. 다중 라벨이라 점수는 양성 증상 확률의 평균, 변조는 BCE 단계에만.'},
    'mag': {'args': ['--mag', '--mag_after', 1, '--mag_beta', .5], 'bce_args': [],
            'title': 'MAG식 1층 비언어 음성 shift',
            'model': 'RoBERTa 1층 뒤 MAG(자기 발화 log-mel 평균·표준편차 256차원, beta 0.5, W_a 0 초기화)',
            'hypothesis': '말 내용이 아닌 음향 통계를 앞쪽 층에 주입하면 비언어 신호가 텍스트 표현에 반영된다',
            'notes': 'Rahman et al. ACL2020 MAG. 입력은 AuT 최종층 대신 비언어 음향 통계, LayerNorm 없이 항등 초기화.'},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_name', required=True)
    parser.add_argument('--enhanced_pretrain', action='store_true')
    parser.add_argument('--foundation', default='output/rx_u1adapt_lora_pretrain/classifier.pt')
    parser.add_argument('--foundation_full', default='data/ckpt/rx_u1adapt_lora_pretrain/best.pt')
    parser.add_argument('--public_backbone',
                        help='public pretrained RoBERTa path/repo; runs fresh A -> C -> D without Mission3 or B')
    parser.add_argument('--adapt_workers', type=int, default=6)
    parser.add_argument('--bs', type=int, default=4)
    parser.add_argument('--accum', type=int, default=4)
    parser.add_argument('--pretrain_bs', type=int, default=8)
    parser.add_argument('--pretrain_accum', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ledger', default='/tmp/dcc-m4-ledger')
    parser.add_argument('--issue', type=int, default=19)
    parser.add_argument('--aut_input', default='wideband', choices=['wideband', 'narrowband'])
    parser.add_argument('--audio_only', action='store_true')
    parser.add_argument('--variant', default='none', choices=sorted(VARIANTS),
                        help='extra audio path added to the rx_align classification stages (models/roberta_xattn/fusion.py)')
    args = parser.parse_args()
    if args.public_backbone:
        if args.enhanced_pretrain or args.audio_only or args.variant != 'none' or args.aut_input != 'wideband':
            raise ValueError('--public_backbone runs only public RoBERTa A -> C -> D, without enhanced B or variants')
        args.foundation = args.foundation_full = None
    if args.audio_only and (args.enhanced_pretrain or args.aut_input != 'wideband' or args.variant != 'none'):
        raise ValueError('--audio_only runs the AuT on wideband input without audio-text pretraining')
    if args.aut_input == 'narrowband' and not args.enhanced_pretrain:
        raise ValueError('--aut_input narrowband reruns the full rx_align lineage: add --enhanced_pretrain')
    root = Path(__file__).resolve().parent
    out = root / 'output' / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'pipeline.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'config': vars(args), 'completed': []}
    if state['config'] != vars(args):
        raise ValueError('saved pipeline configuration differs; use a new run name')

    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        os.replace(tmp, state_path)

    def announce(body):
        subprocess.run(['gh', 'issue', 'comment', str(args.issue), '--repo', '<ledger-repo>',
                        '--body', body], check=True)

    def stage(name, command):
        if name in state['completed']:
            print(f'[pipeline] already complete: {name}', flush=True)
            return
        state.update(stage=name, status='running')
        state.setdefault('code_refs', {})[name] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        save()
        print('[pipeline]', name, ' '.join(map(str, command)), flush=True)
        announce(f'`{args.run_name}` {name} 시작. GPU={os.environ.get("CUDA_VISIBLE_DEVICES", "all")}.')
        subprocess.run(list(map(str, command)), cwd=root, check=True)
        state['completed'].append(name)
        save()
        announce(f'`{args.run_name}` {name} 완료.')

    def register(name, phase):
        key = 'ledger_' + phase
        if key in state['completed']:
            return
        run_dir = root / 'output' / name
        report = json.loads((run_dir / 'eval_report.json').read_text())['alone']
        exp_id = state.setdefault('exp_ids', {}).setdefault(
            phase, datetime.now().strftime('%y%m%d') + '-dev-jake-kim-' + name.replace('_', '-'))
        save()
        recipe = ('새 accum512 head; BCE+SAM2epoch 뒤0.3weightedBCE+softJaccard1epoch. '
                  'pos_weight=sqrt(fit negatives/positives), headLR10x, 각단계dev strictp>=.5로선택. '
                  'bf16, 단일모델, student특징캐시/int8/FA2/앙상블없음. '
                  '주지표는extra41_p05/41_platt05/42_conf05; 표준fallback/cal/conf08은비준수참고값. '
                  'extra자동vs는비준수기준이라결론에쓰지않으며 올바른strictpaired는별도JSON.')
        if args.audio_only:
            title = '음성만(텍스트 없음): AuT LoRA + 발화 블록 인과 frame Transformer + accum ' + phase
            model = 'Qwen3-Omni AuT LoRA r16 + 공유adapter + 4층 Transformer(1024) + accum512, 텍스트 없음, seed0'
            hypothesis = '텍스트 없이 음성만으로 증상을 얼마나 맞히는지(음성 정보의 상한) 측정한다'
            notes = ('원본 AuT(bf16 고정)+LoRA r16 최종2048 frame, rx_align과 같은 Linear2048->1024+LN adapter와 '
                     '발화내 frame 위치 embedding(0초기화). start slot+발화1..N frame에 4층 pre-LN Transformer(16head, '
                     'FFN4096), frame은 자기/이전 발화 frame만 봄. 발화 t의 마지막 frame에서 accum512 readout(음성 없으면 '
                     'start slot). 사전학습 없음, 텍스트·전사 미사용. LR: BCE 1e-4 / Jaccard 5e-5. ') + recipe
            reference, reference_csv = RX_ALIGN, RX_ALIGN_CSV
        else:
            title = ('강화 대조 사전학습' if args.enhanced_pretrain else '기존 멀티모달 사전학습') + ' + accum ' + phase
            model = 'RoBERTa-large+AuT LoRA+shared CA, block-causal gated accum512, seed0'
            hypothesis = '멀티모달사전학습 표현에accum/Jaccard레시피를적용하면단일모델준수점수가개선된다'
            notes = ('RoBERTa-large+online final AuT LoRA r16, 공유adapter, CA12/16/20. '
                     'CLS-only causal tokenization, block-causal text/audio, whole-call all-prefix supervised mean. '
                     '원래 TAPT 단계는 자체 audio-text 사전학습으로 대체. ') + recipe
            if args.enhanced_pretrain:
                notes += (' 기존fulladaptationbest에서MLM/audio복원+0.1대칭multi-positiveInfoNCE(temp.07)를1epoch추가. '
                          'cross이전text와studentaudio정렬, 동일원문positivegroup,새projection만초기화. '
                          '추가학습량/목표/microbatch차이가함께있어목표만의효과는분리되지않음.')
            reference, reference_csv = REFERENCE, REFERENCE_CSV
            if args.public_backbone:
                title = '공개 RoBERTa 초기화 + 마스킹 복원 A만 + accum ' + phase
                model = f'{args.public_backbone} + AuT LoRA r16 + shared CA12/16/20 + accum512, seed0'
                hypothesis = 'Mission3 초기화와 대조 정렬 B 없이 공개 RoBERTa에서 A/C/D만 학습한 성능을 측정한다'
                notes = ('공개 RoBERTa encoder 가중치에서 새로 시작. Mission3 checkpoint/TAPT 및 기존 M4 A/B '
                         'checkpoint 미사용. A masked text/audio 복원 1ep, contrastive_weight=0; B 과정 없음. '
                         'C/D는 새 A classifier를 이어받음. ') + recipe
                reference, reference_csv = RX_ALIGN, RX_ALIGN_CSV
            if args.variant != 'none':
                v = VARIANTS[args.variant]
                title = f'{v["title"]} (rx_align 사전학습 classifier에서 분류만 재학습) accum {phase}'
                model = 'RoBERTa-large+AuT LoRA+shared CA12/16/20, block-causal accum512, seed0 + ' + v['model']
                hypothesis = v['hypothesis']
                notes = (f'{v["notes"]} 사전학습은 rx_align_accum_pretrain classifier({args.foundation})를 그대로 쓰고 '
                         'BCE 2ep -> Jaccard 1ep 분류 설정은 rx_align_accum과 같음; 새 모듈은 accum head와 같은 LR(10x). ') + notes
                reference, reference_csv = RX_ALIGN, RX_ALIGN_CSV
            if args.aut_input == 'narrowband':
                title = '8 kHz 대역 입력(0–4 kHz log-mel + AuT front end 학습) ' + title
                model = 'RoBERTa-large+AuT(narrowband log-mel, conv front end 학습)+LoRA+shared CA, accum512, seed0'
                hypothesis = '전화 음성(8 kHz)에 맞춘 AuT 입력이 rx_align_accum_jacc의 음성 결합을 개선한다'
                notes = ('rx_align_accum_jacc 전 계보(발화 마스킹 복원 1ep -> +InfoNCE 1ep -> BCE 2ep -> Jaccard 1ep)를 '
                         '같은 설정으로 다시 학습하고 student AuT 입력만 바꿈: 16kHz 발화 구간을 8kHz로 되돌려 '
                         '0–4kHz 128 mel(n_fft256, hop80=10ms, 같은 frame 수), AuT conv2d1-3+conv_out(14.0M) 전체 학습 '
                         '(사전학습 lr1e-4, 분류 base lr). 복원 teacher는 원래대로 원본 AuT+16kHz log-mel. ') + notes
                reference, reference_csv = RX_ALIGN, RX_ALIGN_CSV
        paired = register_strict(
            root=root, ledger=Path(args.ledger), run_dir=run_dir, exp_id=exp_id, reference_id=reference,
            reference_csv=reference_csv, title=title, model=model, hypothesis=hypothesis,
            notes=notes, code_ref='Team3407/jinsuMission4@' + state['code_refs'][phase])
        state['completed'].append(key)
        save()
        announce(f'`{name}` 단일평가/ledger등록 `{exp_id}` 완료. strict4-1={report["41_p05"]:.6f}, '
                 f'4-2={report["42_conf05"]["score"]:.6f}, `{reference}` 대비 {json.dumps(paired)}.')

    try:
        py = sys.executable
        foundation = root / args.foundation if args.foundation else None
        foundation_full = root / args.foundation_full if args.foundation_full else None
        band = ['--aut_input', args.aut_input]
        if args.public_backbone:
            adapt = args.run_name + '_adapt'
            stage('adapt', [py, 'train_adapt.py', '--run_name', adapt, '--public_backbone', args.public_backbone,
                            '--contrastive_weight', 0, '--epochs', 1, '--bs', 4, '--accum', 4, '--aut_lora', 16,
                            '--num_workers', args.adapt_workers, '--seed', args.seed, '--resume', *band])
            foundation = root / 'output' / adapt / 'classifier.pt'
        elif args.aut_input == 'narrowband':
            adapt = args.run_name + '_adapt'  # same settings as rx_u1adapt_lora_pretrain, narrowband student
            stage('adapt', [py, 'train_adapt.py', '--run_name', adapt, '--epochs', 1, '--bs', 4, '--accum', 4,
                            '--aut_lora', 16, '--num_workers', args.workers, '--seed', args.seed, '--resume', *band])
            foundation_full = root / 'data/ckpt' / adapt / 'best.pt'
        if args.enhanced_pretrain:
            pretrain = args.run_name + '_pretrain'
            stage('pretrain', [py, 'train_adapt.py', '--run_name', pretrain, '--init_adaptation', foundation_full,
                               '--contrastive_weight', .1, '--contrastive_temperature', .07, '--epoch_offset', 1,
                               '--epochs', 1, '--bs', args.pretrain_bs, '--accum', args.pretrain_accum,
                               '--aut_lora', 16, '--num_workers', args.workers, '--seed', args.seed, '--resume', *band])
            stage('modality_probe', [py, 'probe_adaptation.py', '--run_name', pretrain, '--bs', args.pretrain_bs,
                                     '--workers', args.workers])
            foundation = root / 'output' / pretrain / 'classifier.pt'
        shared = ['--aut_lora', 16, '--head_type', 'accum', '--accum_dim', 512, '--pos_weight_power', .5,
                  '--head_lr_mult', 10, '--select_dev', '--sam', .05,
                  '--bs', args.bs, '--accum', args.accum, '--num_workers', args.workers,
                  '--seed', args.seed, '--save_every', 500, '--log_every', 100, '--resume']
        variant = VARIANTS[args.variant]
        if args.audio_only:
            common = ['--audio_only', '--audio_mode', 'aligned', *shared]
            init, lr_bce, lr_jacc = [], 1e-4, 5e-5  # new frame Transformer/adapter: no pretrained text weights
        else:
            common = ['--audio_mode', 'aligned', '--scope', 'full', '--aut_shared_final', '--block_causal',
                      '--xattn_checkpoint', *shared, *band, *variant['args']]
            init, lr_bce, lr_jacc = ['--adapt_init', foundation], 1e-5, 5e-6
            if args.public_backbone:
                common += ['--public_backbone', args.public_backbone]
        bce, jacc = args.run_name + '_bce', args.run_name + '_jacc'
        stage('bce', [py, 'train_xattn.py', '--run_name', bce, *init,
                      '--epochs', 2, '--lr', lr_bce, '--loss', 'bce', *common, *variant['bce_args']])
        stage('jacc', [py, 'train_xattn.py', '--run_name', jacc, '--adapt_init', root / 'output' / bce / 'final.pt',
                       '--epochs', 1, '--lr', lr_jacc, '--loss', 'bce_jacc', '--bce_w', .3, '--jacc_w', 1, *common])
        for phase, name in (('bce', bce), ('jacc', jacc)):
            stage('evaluation_' + phase, [py, 'evaluate_xattn.py', '--run_name', name, '--bs', 32,
                                          '--num_workers', args.workers])
            register(name, phase)
        state['status'] = 'done'
        save()
        print(json.dumps({'done': True, 'run': args.run_name, 'experiments': state['exp_ids']}), flush=True)
    except Exception:
        state.update(status='failed', error=traceback.format_exc())
        save()
        announce(f'`{args.run_name}` stage={state.get("stage")} 실패.\n```\n{state["error"][-5000:]}\n```')
        raise


if __name__ == '__main__':
    main()
