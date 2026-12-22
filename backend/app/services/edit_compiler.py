"""把已通过校验的 Edit Script 编译为可执行的 FFmpeg 命令。"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from backend.app.domain.edit_script import EditScript
from backend.app.services.edit_validation import validate_edit_script
from backend.app.services.media_tools import probe_media
from backend.app.services.pause_edit import find_pauses, kept_ranges, select_cuts


class EditCompileError(ValueError):
    """脚本无法在当前项目状态下编译。"""


def _resolution(value: Any) -> str | None:
    if value is None:
        return None
    presets = {"1080p": "scale=-2:1080", "720p": "scale=-2:720", "480p": "scale=-2:480"}
    if value in presets:
        return presets[value]
    if isinstance(value, str) and "x" in value:
        width, height = value.lower().split("x", 1)
        if width.isdigit() and height.isdigit():
            return f"scale={int(width)}:{int(height)}"
    raise EditCompileError(f"不支持的导出分辨率：{value!r}")


def _select_ranges(script: EditScript, shots: dict[str, dict[str, Any]] | None) -> list[tuple[float, float]]:
    selected: list[tuple[float, float]] = []
    pending_index: int | None = None
    for index, operation in enumerate(script.clips):
        op = operation.get("op")
        if op == "SELECT":
            start = operation.get("start_seconds")
            end = operation.get("end_seconds")
            shot_id = operation.get("shot_id")
            if shot_id and shots and shot_id in shots:
                start = shots[shot_id]["start_seconds"]
                end = shots[shot_id]["end_seconds"]
            if start is None or end is None:
                raise EditCompileError(
                    f"clips[{index}] 的 SELECT 尚未解析为时间范围。语义检索需要先写入 start_seconds、end_seconds 或 shot_id。"
                )
            selected.append((float(start), float(end)))
            pending_index = len(selected) - 1
        elif op == "TRIM":
            if pending_index is None:
                raise EditCompileError(f"clips[{index}] 的 TRIM 前没有 SELECT")
            start, end = selected[pending_index]
            if operation.get("start_seconds") is not None:
                start = float(operation["start_seconds"])
            if operation.get("end_seconds") is not None:
                end = float(operation["end_seconds"])
            start = max(0.0, start - float(operation.get("pre_roll", 0) or 0))
            end = end + float(operation.get("post_roll", 0) or 0)
            if end <= start:
                raise EditCompileError(f"clips[{index}] 的 TRIM 结果没有正时长")
            selected[pending_index] = (start, end)
    if not selected:
        raise EditCompileError("脚本没有可编译的 SELECT")
    return selected


def compile_edit_script(
    script: EditScript | dict[str, Any],
    source_video: str | Path,
    output_video: str | Path,
    *,
    shots: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """生成 FFmpeg 参数，不直接执行命令。"""

    if isinstance(script, dict):
        script = EditScript.from_dict(script)
    source = Path(source_video)
    target = Path(output_video)
    metadata = probe_media(source)
    source_duration = float(metadata.get("format", {}).get("duration", 0))
    validation = validate_edit_script(script, source_duration=source_duration)
    if not validation.valid:
        messages = "；".join(f"{issue.path} {issue.message}" for issue in validation.issues)
        raise EditCompileError(f"脚本校验失败：{messages}")
    ranges = _select_ranges(script, shots)
    target.parent.mkdir(parents=True, exist_ok=True)
    export = next(item for item in reversed(script.clips) if item.get("op") == "EXPORT")
    export_format = export.get("format", target.suffix.lstrip(".") or "mp4")
    if target.suffix.lower() != f".{export_format}":
        target = target.with_suffix(f".{export_format}")

    subtitle = next((item for item in script.clips if item.get("op") == "SUBTITLE"), None)
    pause = next((item for item in script.clips if item.get("op") == "DELETE_SILENCE"), None)
    resolution = _resolution(export.get("resolution"))
    has_audio = any(item.get("codec_type") == "audio" for item in metadata.get("streams", []))
    if pause:
        try:
            detected = find_pauses(source) if has_audio and "cuts" not in pause else ()
            pieces = []
            for n, (start, end) in enumerate(ranges, 1):
                gaps = ([(c["start"], c["end"]) for c in pause["cuts"] if c["segment"] == n]
                        if "cuts" in pause else select_cuts(detected, start, end))
                pieces.extend(kept_ranges(start, end, gaps))
        except ValueError as exc:
            raise EditCompileError(str(exc)) from exc
        if pieces != ranges and subtitle:
            raise EditCompileError("请在工作台导出，缩短停顿后需要按成片时间轴重排字幕")
        if len(pieces) > 64:
            raise EditCompileError("超过 64 个渲染片段，请分段处理")
        if (script.target_duration_seconds is not None and
                abs(sum(b-a for a, b in pieces) - script.target_duration_seconds) > 0.5):
            raise EditCompileError("缩短停顿后与目标时长偏差超过 0.5 秒")
        ranges = pieces

    # 单片段使用输入后的 -ss，保证时间轴精度。多片段使用 trim/concat 滤镜图。
    if len(ranges) == 1:
        start, end = ranges[0]
        args = ["-y", "-i", str(source), "-ss", f"{start:.3f}", "-to", f"{end:.3f}"]
        filters: list[str] = []
        if resolution:
            filters.append(resolution)
        if subtitle:
            subtitle_source = subtitle.get("path") or subtitle.get("source")
            if subtitle_source not in {None, "asr"}:
                filters.append(f"subtitles={shlex.quote(str(subtitle_source))}")
        if filters:
            args += ["-vf", ",".join(filters)]
        args += ["-c:v", "libx264"]
        if has_audio:
            args += ["-c:a", "aac"]
        else:
            args += ["-an"]
        args.append(str(target))
        return args

    graph: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index, (start, end) in enumerate(ranges):
        video_label = f"v{index}"
        graph.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[{video_label}]")
        video_labels.append(f"[{video_label}]")
        if has_audio:
            audio_label = f"a{index}"
            audio_filter = f"atrim=start={start:.3f}:end={end:.3f}"
            graph.append(f"[0:a]{audio_filter},asetpts=PTS-STARTPTS[{audio_label}]")
            audio_labels.append(f"[{audio_label}]")
    if has_audio:
        concat_label = "vout"
        concat_inputs = "".join(video + audio for video, audio in zip(video_labels, audio_labels))
        graph.append(concat_inputs + f"concat=n={len(ranges)}:v=1:a=1[{concat_label}][aout]")
    else:
        concat_label = "vout"
        graph.append("".join(video_labels) + f"concat=n={len(ranges)}:v=1:a=0[{concat_label}]")
    if resolution:
        graph.append(f"[{concat_label}]{resolution}[vfinal]")
        map_video = "[vfinal]"
    else:
        map_video = f"[{concat_label}]"
    args = ["-y", "-i", str(source), "-filter_complex", ";".join(graph), "-map", map_video]
    if has_audio:
        args += ["-map", "[aout]"]
    args += ["-c:v", "libx264"]
    if has_audio:
        args += ["-c:a", "aac"]
    else:
        args += ["-an"]
    args.append(str(target))
    return args
