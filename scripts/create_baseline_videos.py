"""生成六段合成基线视频。

这些文件只用于工程冒烟测试，不属于论文数据集，也不用于填写功能指标实测值。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "baseline" / "raw"


def find_ffmpeg() -> str:
    configured = os.getenv("VIDEO_ASSISTANT_FFMPEG")
    if configured and Path(configured).exists():
        return configured
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidates = list(Path(os.getenv("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages").glob("Gyan.FFmpeg.Shared_*/*/bin/ffmpeg.exe"))
    if candidates:
        return str(candidates[0])
    raise FileNotFoundError("未找到 ffmpeg，请设置 VIDEO_ASSISTANT_FFMPEG")


def make_video(ffmpeg: str, output: Path, patterns: list[str], audio: bool) -> None:
    inputs: list[str] = []
    for pattern in patterns:
        inputs.extend(["-f", "lavfi", "-i", pattern])
    filter_parts = [f"[{i}:v]" for i in range(len(patterns))]
    filter_complex = "".join(filter_parts) + f"concat=n={len(patterns)}:v=1:a=0[v]"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inputs]
    if audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=6"])
    cmd.extend(["-filter_complex", filter_complex, "-map", "[v]"])
    if audio:
        cmd.extend(["-map", f"{len(patterns)}:a"])
    cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
    if audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(output))
    subprocess.run(cmd, check=True)


def main() -> int:
    ffmpeg = find_ffmpeg()
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("oral_01.mp4", ["color=c=red:s=320x240:r=25:d=2", "color=c=blue:s=320x240:r=25:d=2", "color=c=green:s=320x240:r=25:d=2"], True),
        ("oral_02.mp4", ["testsrc2=size=320x240:rate=25:duration=2", "color=c=yellow:s=320x240:r=25:d=2", "testsrc2=size=320x240:rate=25:duration=2"], True),
        ("interview_01.mp4", ["color=c=white:s=320x240:r=25:d=1.5", "color=c=black:s=320x240:r=25:d=1.5", "color=c=white:s=320x240:r=25:d=1.5", "color=c=black:s=320x240:r=25:d=1.5"], True),
        ("interview_02.mp4", ["color=c=purple:s=320x240:r=25:d=2", "color=c=orange:s=320x240:r=25:d=2", "color=c=purple:s=320x240:r=25:d=2"], True),
        ("scenery_01.mp4", ["color=c=darkgreen:s=320x240:r=25:d=3", "color=c=skyblue:s=320x240:r=25:d=3"], False),
        ("scenery_02.mp4", ["testsrc=size=320x240:rate=25:duration=2", "color=c=navy:s=320x240:r=25:d=2", "testsrc=size=320x240:rate=25:duration=2"], False),
    ]
    for filename, patterns, audio in specs:
        target = OUT / filename
        make_video(ffmpeg, target, patterns, audio)
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

