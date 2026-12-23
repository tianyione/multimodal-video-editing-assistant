"""记录已识别的原片区间。只填补空缺，不覆盖已有字幕及其人工删除记录。"""

from backend.app.domain.models import Subtitle
from backend.app.services.subtitle_pipeline import split_word_timestamps


def coverage(video):
    ranges = video.metadata.get("speech_ranges")
    if ranges:
        return ranges
    last = video.metadata.get("speech_until", 0)
    return [[0, last]] if last else []


def missing(ranges, start, end):
    for a, b in ranges:
        if a > start:
            yield start, min(a, end)
        start = max(start, b)
        if start >= end:
            return
    if end > start:
        yield start, end


def append_block(video, start, end, records):
    ranges = coverage(video)
    occupied = sorted(ranges + [[s.start_seconds, s.end_seconds] for s in video.subtitles])
    before = len(video.subtitles)
    additions = []
    for a, b in missing(occupied, start, end):
        for i, cue in enumerate(records):
            if cue["start"] >= b or cue["end"] <= a:
                continue
            parts = [cue]
            if cue["start"] < a or cue["end"] > b:
                words = cue.get("words") or [dict(word=cue["text"], start=cue["start"], end=cue["end"])]
                parts = split_word_timestamps(
                    dict(word=w["word"], start=max(a,w["start"]), end=min(b,w["end"]))
                    for w in words if a <= (w["start"]+w["end"])/2 < b)
            for part in parts:
                key = f"block_{start}_{i}" if not ranges or start >= ranges[-1][1] else f"fill_{start}_{end}_{i}"
                if part is not cue:
                    key += f"_{len(additions)}"
                additions.append(Subtitle(key, part["text"], part["start"], part["end"], words=part.get("words", [])))
                if cue.get("recovered"):
                    video.metadata.setdefault("speech_recovery_ranges", []).append([part["start"], part["end"]])
    video.subtitles = sorted(video.subtitles + additions, key=lambda s: s.start_seconds)
    merged = []
    for a, b in sorted(ranges + [[start, end]]):
        if merged and merged[-1][1] >= a:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    until = merged[0][1] if merged[0][0] == 0 else 0
    video.metadata.update(speech_ranges=merged, speech_until=until,
                          asr_status="partial" if until < video.duration_seconds else "success_isolated_environment")
    return len(video.subtitles)-before
