"""阶段 0 环境检查。

只读取本机环境，不安装依赖、不调用云端接口、不处理视频。
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command_version(command: str, args: list[str]) -> str:
    executable = shutil.which(command)
    if not executable and command in {"ffmpeg", "ffprobe"}:
        roots = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        candidates = list(roots.glob(f"Gyan.FFmpeg.Shared_*/*/bin/{command}.exe"))
        executable = str(candidates[0]) if candidates else None
    if not executable:
        return "未找到"
    try:
        result = subprocess.run([executable, *args], capture_output=True, text=True, timeout=10)
    except Exception as exc:  # pragma: no cover
        return f"调用失败：{exc}"
    first_line = (result.stdout or result.stderr).splitlines()
    return first_line[0] if first_line else "已找到但无版本输出"


def module_state(name: str) -> str:
    return "已安装" if importlib.util.find_spec(name) else "未安装"


def main() -> int:
    print(f"Python：{sys.version.split()[0]}")
    print(f"平台：{platform.platform()}")
    print(f"FFmpeg：{command_version('ffmpeg', ['-version'])}")
    print(f"NVIDIA 工具：{command_version('nvidia-smi', ['--query-gpu=name', '--format=csv,noheader'])}")
    for module in ("fastapi", "torch", "whisper", "faster_whisper", "faiss", "open_clip"):
        print(f"模块 {module}：{module_state(module)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

