"""最小 FFmpeg 裁剪渲染器。

正式版本由 Edit Script 编译器调用。这里先固定精确 seek 的参数位置和基础错误校验。
"""

from __future__ import annotations

from pathlib import Path

from backend.app.services.edit_compiler import EditCompileError, compile_edit_script
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.media_tools import probe_media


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


def render_edit_script(
    script: dict,
    source: str | Path,
    target: str | Path,
    *,
    shots: dict[str, dict] | None = None,
) -> dict:
    """校验、编译并执行 Edit Script，返回可审计的渲染结果。"""

    args = compile_edit_script(script, source, target, shots=shots)
    output = Path(args[-1])
    run_ffmpeg(args[:-1] + [str(output)])
    if not output.exists() or output.stat().st_size <= 0:
        raise RuntimeError(f"FFmpeg 未生成有效输出文件：{output}")
    metadata = probe_media(output)
    duration = float(metadata.get("format", {}).get("duration", 0) or 0)
    if duration <= 0:
        raise RuntimeError(f"渲染结果时长无效：{output}")
    return {
        "status": "success",
        "target": str(output),
        "duration_seconds": round(duration, 3),
        "size_bytes": output.stat().st_size,
        "args": args,
    }


