"""仅对词级转写长空白中经 VAD 确认有人声的区域重试一次。"""

import re


def gaps(records, duration, minimum=4):
    end = 0.
    for row in records:
        if row["start"] - end >= minimum:
            yield end, row["start"]
        end = max(end, row["end"])
    if duration - end >= minimum:
        yield end, duration


def recover(wav, records, model, language):
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import get_speech_timestamps
    from backend.app.services.subtitle_pipeline import split_word_timestamps

    audio = decode_audio(str(wav), sampling_rate=16000)
    extra = []
    for left, right in gaps(records, len(audio)/16000):
        section = audio[round(left*16000):round(right*16000)]
        voiced = get_speech_timestamps(section, speech_pad_ms=80, min_silence_duration_ms=300)
        if sum(s["end"]-s["start"] for s in voiced) < 16000:
            continue
        segments, _ = model.transcribe(
            section, language=language, beam_size=3 if language == "zh" else 1,
            condition_on_previous_text=False, vad_filter=False, word_timestamps=True,
            temperature=0.0,
        )
        words = []
        for segment in segments:
            if (segment.avg_logprob < -1 or segment.no_speech_prob > .8 or
                    re.search(r"(.{2,12})\1{3,}", segment.text)):
                continue
            for w in segment.words or []:
                if w.start is None or w.end is None:
                    continue
                if not any(s["start"] <= w.end*16000 and w.start*16000 <= s["end"] for s in voiced):
                    continue
                a, b = max(left, left+w.start), min(right, left+w.end)
                if b >= a:
                    words.append(dict(start=a, end=b, word=w.word))
        extra.extend(dict(r, recovered=True) for r in split_word_timestamps(words))
    return sorted(records + extra, key=lambda r: r["start"])
