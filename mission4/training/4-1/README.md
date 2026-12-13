# Mission 4-1 학습 기록

Mission 4-1 앙상블(Qwen3.8-27B 전사 분류기 + PE 확장 RoBERTa 전사·음성 분류기)의 **학습 코드와 학습 로그**다. 학습 설정·명령·로그는 각 노트북에 있다.

```
4-1/
  train_qwen_27B/            Qwen3.8-27B 텍스트 분류기 (q38_text_s0) → checkpoints/qwen38_text.pt
    training.ipynb             단계별 설정·명령·실제 로그(셀 출력). 마지막 셀 RUN = True면 재학습
    training_logs.txt · evidence/   원본 학습 로그·설정·평가 보고
    code/                      학습 코드 (run_qwen_xattn.py → train_qwen_cls.py)
    requirements.txt · requirements_freeze.txt
  train_roberta/             공개 RoBERTa + 음성(AuT) 분류기 A → C → D (cnu_public_acd_s0_rx)
    training.ipynb · training_logs.txt · evidence/ · code/ · requirements*.txt
    pe1024/                    최종 RoBERTa: 위치 임베딩 512 → 1,024 확장 + 1 epoch (rx_pe1024_m41) → checkpoints/roberta_public.pt
      training.ipynb · evidence/ · code_overlay/(이 학습의 소스 변경분)
  make_checkpoint/
    convert_qwen38_nf4.py      공개 Qwen3.8-27B → 최종 제출/assets/qwen38_nf4 (언어모델만 NF4 저장, 실행 시 양자화와 비트 단위 동일)
```

## 제출 체크포인트 구성 (`최종 제출/`)
| 파일 | 만드는 방법 |
|---|---|
| `checkpoints/qwen38_text.pt` | `train_qwen_27B` 학습의 epoch 2 체크포인트(LoRA + head) |
| `checkpoints/roberta_public.pt` | `train_roberta/pe1024` 학습의 최종 체크포인트 (위치 임베딩 1,026행 확인) |
| `checkpoints/ensemble.pt` | 실행 설정: 증상별 혼합 비율, 자산 경로, 기반 모델 커밋 |
| `assets/qwen38_nf4/` | `python make_checkpoint/convert_qwen38_nf4.py --src <Qwen3.8-27B@37561816> --out assets/qwen38_nf4` |
| `assets/aut/` | Qwen3-Omni-30B-A3B-Instruct@26291f7의 `thinker.audio_tower` 가중치만 추출 (`asset_manifest.json`에 sha256) |
| `assets/roberta/` | klue/roberta-large@28d9112 토크나이저 + 위치 테이블 1,026행 config |

