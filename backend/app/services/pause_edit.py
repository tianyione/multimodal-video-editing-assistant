"""使用本机 Silero VAD 找出语句间可安全缩短的低能量区间。"""

import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from backend.app.services.media_tools import ffmpeg_environment, find_executable

RATE = 16000
MIN_GAP = 0.8
PADDING = 0.2


def detect_block(audio):
    import numpy as np
    from faster_whisper.vad import get_speech_timestamps

    speech = get_speech_timestamps(audio, threshold=0.35, min_silence_duration_ms=450, speech_pad_ms=0)
    for prev, nxt in zip(speech, speech[1:]):
        # 只处理两侧均有语音的间隙，保留片头、片尾和没有人声的空镜。
        a, b = prev["end"], nxt["start"]
        if b - a < MIN_GAP * RATE:
            continue
        start = math.ceil((a / RATE + PADDING) * 25)
        end = math.floor((b / RATE - PADDING) * 25)
        # 按 25 fps 向内取整。若任一帧有明显声响，保守保留整个间隙。
        blocks = audio[start * 640:end * 640].reshape(-1, 640)
        if np.max(np.mean(blocks ** 2, axis=1)) < 10 ** (-35 / 10):
            yield (start / 25, end / 25)


def scan(source):
    import numpy as np

    binary = find_executable("ffmpeg")
    args = [binary, "-nostdin", "-v", "error", "-i", source, "-map", "0:a:0",
            "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    offset = 0
    gaps = []
    with subprocess.Popen(args, stdout=subprocess.PIPE, env=ffmpeg_environment(binary)) as proc:
        try:
            # 分钟级分块，跨块间隙保留，避免把未知边界判成静音。
            while data := proc.stdout.read(60 * RATE * 4):
                audio = np.frombuffer(data, dtype="<f4")
                if len(audio) >= RATE:
                    gaps.extend((round(a + offset, 3), round(b + offset, 3)) for a, b in detect_block(audio))
                offset += 60
        finally:
            proc.stdout.close()
        if proc.wait():
            raise ValueError("音轨解码失败")
    return gaps


@lru_cache(maxsize=64)
def _cached_scan(source, size, mtime):
    # 仅在子进程加载 VAD，复用项目的隔离 ASR 环境，避免与 CLIP 同驻。
    python = Path(sys.prefix) / "envs" / "video-assistant-asr" / "python.exe"
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1")
    command = [str(python) if python.exists() else sys.executable,
               "-m", "backend.app.services.pause_edit", source]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[3], env=env,
                            capture_output=True, check=True, encoding="utf-8", errors="replace", timeout=600)
    return tuple(tuple(pair) for pair in json.loads(result.stdout))


def find_pauses(source):
    path = Path(source).resolve()
    try:
        stat = path.stat()
        return _cached_scan(str(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("无法分析停顿，请检查本机 Faster-Whisper 和音轨，或关闭缩短停顿") from exc


def select_cuts(gaps, start, end, cues=(), fade=0):
    cuts = []
    for a, b in gaps:
        if a < start + fade + PADDING or b > end - fade - PADDING:
            continue
        # 句中停顿可缩短，但不吞掉字幕的起止边界或任何带时间戳的词。
        protected = False
        for cue in cues:
            if cue.start_seconds >= b or cue.end_seconds <= a:
                continue
            if cue.start_seconds >= a or cue.end_seconds <= b:
                protected = True
                break
            try:
                if any(float(w["start"]) < b and float(w["end"]) > a for w in cue.words):
                    protected = True
                    break
            except (TypeError, KeyError, ValueError):
                protected = True
                break
        if not protected:
            cuts.append((a, b))
    return cuts


def kept_ranges(start, end, cuts):
    cursor = start
    for a, b in cuts:
        if not cursor < a < b < end:
            raise ValueError("停顿区间必须在片段内部且有序、无重叠")
        yield cursor, a
        cursor = b
    yield cursor, end


def collapse_time(t, cuts):
    return round(t - sum(max(0, min(t, b) - a) for a, b in cuts), 3)


if __name__ == "__main__":
    print(json.dumps(scan(sys.argv[1])))
