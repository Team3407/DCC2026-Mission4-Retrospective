"""Helpers shared by the ``*_train/train.ipynb`` training notebooks."""

from __future__ import annotations

import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # m3_inference/


def run(command: list[str], *, env: dict | None = None, cwd: Path | None = None, log: Path | None = None) -> None:
    """학습 명령을 실행하고 하위 프로세스 출력을 줄 단위로 스트리밍한다.

    자식 출력을 파이프로 받아 현재 프로세스에서 출력하므로 노트북 셀에 표시된다.
    자식이 상속된 stdout에 직접 쓰면 노트북 셀 출력으로 전달되지 않는다.
    ``log``가 지정되면 모든 줄을 파일에 덧붙여 실행 중에도 확인할 수 있다.
    종료 코드가 0이 아니면 CalledProcessError를 발생시킨다.
    """
    lines = ["$ " + " ".join(str(c) for c in command)]
    sink = log.open("a", encoding="utf-8") if log else None
    try:
        def emit(line: str) -> None:
            """출력 줄을 콘솔과 지정된 로그 파일에 기록하고 즉시 반영한다."""
            print(line, end="" if line.endswith("\n") else "\n", flush=True)
            if sink:
                sink.write(line if line.endswith("\n") else line + "\n")
                sink.flush()
        emit(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {lines[0]}")
        process = subprocess.Popen([str(c) for c in command], cwd=cwd, env={**os.environ, **(env or {})},
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in process.stdout:
            emit(line)
        code = process.wait()
        emit(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] exit {code}")
    finally:
        if sink:
            sink.close()
    if code:
        raise subprocess.CalledProcessError(code, command)


def python() -> str:
    """현재 실행 중인 Python 인터프리터의 경로를 반환한다."""
    return sys.executable


def replace(source: Path, target: Path) -> None:
    """source를 target 디렉터리의 임시 파일로 복사한 뒤 원자적으로 교체한다.

    target의 상위 디렉터리가 없으면 먼저 만들고 교체 경로를 출력한다.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)
    print(f"replaced {target}", flush=True)


def replace_files(source_dir: Path, target_dir: Path, names: list[str]) -> None:
    """지정한 파일들을 source_dir에서 target_dir로 하나씩 원자적으로 복사한다."""
    for name in names:
        replace(source_dir / name, target_dir / name)
