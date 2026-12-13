# weights

체크포인트는 Git에 넣지 않고 Google Drive 폴더 `m3_inference_weights`에 둔다.

- 폴더: <team-drive-folder>

폴더 안의 구조를 그대로 이 `weights/` 아래에 둔다.

```text
weights/
├── team_sam/
│   ├── backbone/{config.json, tokenizer.json, tokenizer_config.json}
│   ├── sam3ep_s0.pt            # 642MB
│   └── sam3ep_s44.pt           # 642MB
└── qwen3_4b_1024_tw_raw/
    ├── adapter/{adapter_config.json, adapter_model.safetensors}   # 126MB
    └── base/                   # Qwen/Qwen3-4B-Instruct-2507 원본 (7.6GB)
```

다운로드 방법:
- 폴더 접근 권한이 있으면 Drive 웹에서 받아 압축을 풀어 위 경로에 둔다.
- 링크 공유가 켜져 있으면 다음 명령으로 받을 수 있다.

```bash
pip install gdown
gdown --folder <team-drive-folder> -O weights
```

`base/`는 Hugging Face의 `Qwen/Qwen3-4B-Instruct-2507`과 같은 파일이므로 그쪽에서 받아도 된다.
