"""Faster-Whisper 字幕处理接口。

推荐在 `video-assistant-asr` 隔离环境中运行，避免 Anaconda 主环境的 CTranslate2 原生冲突。
"""

from __future__ import annotations

from pathlib import Path


def format_srt_time(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_part, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d},{millis:03d}"


def transcribe_to_srt(audio_or_video: str | Path, model_name: str = "tiny", language: str | None = None, *, loaded_model=None) -> tuple[list[dict], str]:
    from backend.app.services.subtitle_pipeline import split_word_timestamps
    from faster_whisper import WhisperModel

    model = loaded_model or WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
    segments, info = model.transcribe(
        str(audio_or_video),
        language=language,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt="以下是简体中文的语音转写，使用中文标点。" if language == "zh" else None,
        beam_size=3 if language == "zh" else 1,
    )
    raw_words: list[dict] = []
    fallback_segments: list[dict] = []
    for segment in segments:
        words = []
        for word in segment.words or []:
            if word.start is not None and word.end is not None:
                words.append({"word": word.word, "start": float(word.start), "end": float(word.end)})
        text = segment.text.strip()
        if text:
            if words:
                raw_words.extend(words)
            else:
                fallback_segments.append({"start": float(segment.start), "end": float(segment.end), "text": text, "words": []})
    records = split_word_timestamps(raw_words) if raw_words else fallback_segments
    lines: list[str] = []
    for index, record in enumerate(records, start=1):
        lines.extend(
            [
                str(index),
                f"{format_srt_time(record['start'])} --> {format_srt_time(record['end'])}",
                record["text"],
                "",
            ]
        )
    return records, "\n".join(lines)

