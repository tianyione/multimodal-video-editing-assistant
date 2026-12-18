"""最小 FFmpeg 裁剪渲染器。

正式版本由 Edit Script 编译器调用。这里先固定精确 seek 的参数位置和基础错误校验。
"""

from __future__ import annotations

from pathlib import Path

from backend.app.services.media_tools import run_ffmpeg


def render_trim(source: str | Path, target: str | Path, start_seconds: float, end_seconds: float) -> Path:
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("裁剪时间范围无效")
    output = Path(target)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-i",
            str(source),
            "-ss",
            f"{start_seconds:.3f}",
            "-to",
            f"{end_seconds:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            str(output),
        ]
    )
    return output

