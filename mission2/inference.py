"""Mission 2 제출 명령용 진입점. 실제 추론은 기존 mission2/inference.py가 수행한다.

    python inference.py --audio_dir {wav folder} --label_dir {json folder} \
        --ckpt_path mission2.zip --output ./outputs/mission2.csv

기존 main()을 그대로 호출하므로 인자 파싱·전처리·모델 추론·CSV 저장을 중복 구현하지 않는다.
"""

from mission2.inference import main


if __name__ == "__main__":
    main()
