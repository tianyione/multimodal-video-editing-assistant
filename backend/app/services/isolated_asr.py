"""通过独立 Conda 环境运行 Faster-Whisper。

主服务不会默认启动该子进程，只有显式设置
`VIDEO_ASSISTANT_RUN_ISOLATED_ASR=1` 时才使用，避免 Anaconda 主环境里的
CTranslate2 原生冲突影响 WebUI。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


def run_isolated_asr(
    source: str | Path,
    output_dir: str | Path,
    environment: str = "video-assistant-asr",
    model: str = "tiny",
    language: str | None = None,
) -> list[dict]:
    conda = shutil.which("conda") or shutil.which("conda.exe")
    if not conda:
        raise RuntimeError("当前系统找不到 conda，无法启动隔离 ASR 环境")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[3] / "scripts" / "transcribe_with_isolated_env.py"
    env = os.environ.copy()
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["no_proxy"] = "localhost,127.0.0.1"
    # Conda 在中文工作区回显子进程路径时可能使用系统 GBK，导致子进程
    # 已经写完字幕却被父进程以 UnicodeEncodeError 判为失败。
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    subprocess.run(
        [
            conda,
            "run",
            "-n",
            environment,
            "python",
            str(script),
            "--source",
            str(source),
            "--output-dir",
            str(output),
            "--model",
            model,
        ]
        + (["--language", language] if language else []),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    transcript_path = output / "transcript.json"
    return json.loads(transcript_path.read_text(encoding="utf-8"))

