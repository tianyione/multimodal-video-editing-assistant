"""字幕记录的编辑、校验和 SRT/ASS 导出。"""

from __future__ import annotations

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
        if not text:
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
        if previous_end is not None and current_words and item["start"] - previous_end >= pause_seconds:
            flush()
        current_words.append(item)
        compact_text = "".join(str(entry["word"]).replace(" ", "") for entry in current_words)
        token = item["word"].strip()
        if (token and token[-1] in "。！？；.!?;") or len(compact_text) >= max_chars:
            flush()
        previous_end = item["end"]
    flush()
    return records


def validate_subtitles(records: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    previous_end = 0.0
    for index, record in enumerate(records):
        start = float(record.get("start", 0))
        end = float(record.get("end", 0))
        text = str(record.get("text", "")).strip()
        if end <= start:
            issues.append(f"records[{index}] 结束时间必须晚于开始时间")
        if start < previous_end:
            issues.append(f"records[{index}] 与上一条字幕重叠")
        if not text:
            issues.append(f"records[{index}] 文本不能为空")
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
        "Style: Default,Microsoft YaHei,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,40,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for record in records:
        text = str(record["text"]).replace("\n", r"\\N")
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
    issues = validate_subtitles(updated)
    if issues:
        raise ValueError("；".join(issues))
    return updated
