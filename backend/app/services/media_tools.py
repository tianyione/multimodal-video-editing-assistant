"""FFmpeg 和 FFprobe 工具定位与调用。"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def find_executable(name: str) -> str:
    configured = os.getenv(f"VIDEO_ASSISTANT_{name.upper()}")
    if configured and Path(configured).exists():
        return configured

    found = shutil.which(name)
    if found:
        return found

    local_app_data = Path(os.getenv("LOCALAPPDATA", ""))
    if local_app_data.exists():
        pattern = f"Gyan.FFmpeg.Shared_*/*/bin/{name}.exe"
        candidates = list((local_app_data / "Microsoft" / "WinGet" / "Packages").glob(pattern))
        if candidates:
            return str(candidates[0])

    raise FileNotFoundError(f"未找到 {name}，请设置 VIDEO_ASSISTANT_{name.upper()}")


def ffmpeg_environment(ffmpeg: str) -> dict[str, str]:
    """为 ffmpeg-python 和 TransNet V2 补充可执行文件目录。"""

    env = os.environ.copy()
    directory = str(Path(ffmpeg).parent)
    env["PATH"] = directory + os.pathsep + env.get("PATH", "")
    return env


def run_ffmpeg(args: list[str], *, ffmpeg: str | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    binary = ffmpeg or find_executable("ffmpeg")
    return subprocess.run(
        [binary, "-hide_banner", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ffmpeg_environment(binary),
    )


def probe_media(path: str | Path, *, ffprobe: str | None = None) -> dict:
    binary = ffprobe or find_executable("ffprobe")
    result = subprocess.run(
        [
            binary,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ffmpeg_environment(binary),
    )
    import json

    return json.loads(result.stdout)

