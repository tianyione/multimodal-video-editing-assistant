"""字幕记录的编辑、校验和 SRT/ASS 导出。"""

from __future__ import annotations

import math
from typing import Any, Iterable

from backend.app.services.asr_pipeline import format_srt_time


def split_word_timestamps(
    words: Iterable[dict[str, Any]],
    *,
    max_chars: int = 20,
    pause_seconds: float = 0.65,
) -> list[dict[str, Any]]:
    """按标点、停顿和长度把词级时间戳整理成字幕记录。"""

    records: list[dict[str, Any]] = []
    current_words: list[dict[str, Any]] = []

    def flush() -> None:
        if not current_words:
            return
        text = "".join(str(item.get("word", "")) for item in current_words).strip()
        if not text or current_words[-1]["end"] <= current_words[0]["start"]:
            current_words.clear()
            return
        records.append(
            {
                "start": float(current_words[0]["start"]),
                "end": float(current_words[-1]["end"]),
                "text": text,
                "words": [dict(item) for item in current_words],
            }
        )
        current_words.clear()

    previous_end: float | None = None
    for raw in words:
        if raw.get("start") is None or raw.get("end") is None:
            continue
        item = {
            "word": str(raw.get("word", "")),
            "start": float(raw["start"]),
            "end": float(raw["end"]),
        }
        if not math.isfinite(item["start"]) or not math.isfinite(item["end"]):
            continue
        item["start"] = max(0, item["start"], previous_end or 0)
        item["end"] = max(item["start"], item["end"])
        if current_words:
            length = sum(len(w["word"].strip()) for w in current_words)
            pause = item["start"] - previous_end
            if (pause >= pause_seconds or (pause >= 0.3 and length >= 8) or
                    length + len(item["word"].strip()) > max_chars):
                flush()
        current_words.append(item)
        compact_text = "".join(str(entry["word"]).replace(" ", "") for entry in current_words)
        token = item["word"].strip()
        if (token and token[-1] in "。！？；.!?;") or len(compact_text) >= max_chars or (
                token and token[-1] in "，,：" and len(compact_text) >= 10):
            flush()
        previous_end = item["end"]
    flush()
    return records


def validate_subtitles(records: list[dict[str, Any]], duration=None) -> list[str]:
    issues: list[str] = []
    previous_end = 0.0
    for index, record in enumerate(records):
        try:
            start = float(record["start"])
            end = float(record["end"])
        except (TypeError, ValueError, KeyError):
            issues.append(f"records[{index}] 请填写有效的起止秒数")
            continue
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or (
                duration is not None and end > duration + 1e-6):
            issues.append(f"records[{index}] 时间超出素材范围")
        text = record.get("text")
        if end <= start:
            issues.append(f"records[{index}] 结束时间必须晚于开始时间")
        if start < previous_end:
            issues.append(f"records[{index}] 与上一条字幕重叠")
        if not isinstance(text, str) or not text.strip():
            issues.append(f"records[{index}] 文本不能为空")
        if not isinstance(record.get("words", []), list):
            issues.append(f"records[{index}] 词级时间戳应为数组")
        previous_end = end
    return issues


def records_to_ass(records: list[dict[str, Any]], style: str = "Default") -> str:
    def ass_time(seconds: float) -> str:
        total_centiseconds = int(round(seconds * 100))
        hours, remainder = divmod(total_centiseconds, 360000)
        minutes, remainder = divmod(remainder, 6000)
        secs, centiseconds = divmod(remainder, 100)
        return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Microsoft YaHei,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,70,70,65,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for record in records:
        plain = str(record["text"]).translate(str.maketrans("\\{}", "＼｛｝"))
        text = r"\N".join(plain.splitlines())
        lines.append(
            f"Dialogue: 0,{ass_time(float(record['start']))},{ass_time(float(record['end']))},{style},,0,0,0,,{text}"
        )
    return "\n".join(lines) + "\n"


def update_subtitle(records: list[dict[str, Any]], index: int, *, text: str | None = None, start: float | None = None, end: float | None = None) -> list[dict[str, Any]]:
    if index < 0 or index >= len(records):
        raise IndexError(index)
    updated = [dict(record) for record in records]
    record = updated[index]
    if text is not None:
        record["text"] = text
    if start is not None:
        record["start"] = float(start)
    if end is not None:
        record["end"] = float(end)
    if record != records[index]:
        record["words"] = []
    issues = validate_subtitles(updated)
    if issues:
        raise ValueError("；".join(issues))
    return updated


def records_to_srt(records):
    return "\n".join(
        f"{i}\n{format_srt_time(r['start'])} --> {format_srt_time(r['end'])}\n{r['text']}\n"
        for i, r in enumerate(records, 1)
    )


def timeline_subtitles(project, segments, fade):
    """按时间轴顺序投影原字幕，叠化区在中点交接。已改写的句子不套用旧词时间戳。"""
    videos = {video.video_id: video for video in project.videos}
    offset = 0.0
    records = []
    for index, part in enumerate(segments):
        left = part.start + (fade / 2 if index else 0)
        right = part.end - (fade / 2 if index < len(segments) - 1 else 0)
        for cue in videos[part.video_id].subtitles:
            start, end = max(left, cue.start_seconds), min(right, cue.end_seconds)
            if end - start < 0.04:
                continue
            text = cue.text
            if cue.words and (start > cue.start_seconds or end < cue.end_seconds):
                try:
                    text = "".join(w["word"] for w in cue.words
                                   if start <= (float(w["start"]) + float(w["end"])) / 2 < end).strip()
                except (KeyError, ValueError, TypeError):
                    raise ValueError(f"字幕 {cue.subtitle_id} 的词级时间戳无效") from None
                if not text:
                    continue
            records.append(dict(start=round(offset + start - part.start, 3),
                                end=round(offset + end - part.start, 3), text=text))
        offset += part.end - part.start - fade
    issues = validate_subtitles(records)
    if issues:
        raise ValueError("；".join(issues))
    if not records:
        raise ValueError("所选时间段没有可用字幕，请先添加字幕或取消烧录")
    return records
