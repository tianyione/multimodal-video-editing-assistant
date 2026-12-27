"""按原片时间分块解码，缓存原始词，展示字幕与校订独立。"""

import json
import os
import subprocess
import sys
from pathlib import Path

from backend.app.services.artifact_contracts import sha256_file, stable_hash, write_json
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.stage_cache import asr_version
from backend.app.services.subtitle_pipeline import split_word_timestamps


def windows(duration, first=30, size=120, interval=None):
    origin, limit = interval or (0, duration)
    start = origin
    while start < limit:
        end = min(limit, start + (first if start == origin else size))
        if limit-end < 5:
            end = limit
        yield start, end, max(0, start-2), min(duration, end+2)
        start = end


def global_words(records, left, start, end):
    for record in records:
        for word in record.get("words") or [dict(word=record["text"], start=record["start"], end=record["end"])]:
            a, b = round(left + word["start"], 4), round(left + word["end"], 4)
            if start <= (a+b)/2 < end:
                yield dict(word=word["word"], start=max(a, start), end=min(b, end))


def cached(path):
    try:
        obj = json.loads(path.read_text(encoding="utf8"))
        if stable_hash(obj["records"]) == obj["hash"]:
            return obj["records"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def stream(source, duration, directory, model, lang, publish, stop, size=120, interval=None):
    worker = Path(__file__).resolve().parents[3]/"scripts"/"speech_blocks.py"
    env_python = Path(sys.prefix)/"envs"/"video-assistant-asr"/"python.exe"
    command = ([str(env_python)] if env_python.exists() else
               ["conda", "run", "--no-capture-output", "-n", "video-assistant-asr", "python"])
    # 分块大小和区间会改变上下文、接缝和输出，必须进入缓存键，避免
    # 60/120/180 秒实验或用户改参数时误复用另一种分块结果。
    version = stable_hash([sha256_file(source), asr_version(model, lang), sha256_file(worker),
                           sha256_file(__file__), sha256_file(Path(__file__).with_name("speech_repair.py")),
                           {"first": 30, "size": size, "interval": interval}])
    folder = directory / version
    folder.mkdir(parents=True, exist_ok=True)
    proc = None
    try:
        for start, end, left, right in windows(duration, size=size, interval=interval):
            if stop.is_set():
                return
            block = folder / f"{start}-{end}-{right}.json"
            records = cached(block)
            if records is None:
                if proc is None:
                    proc = subprocess.Popen([*command, "-u", str(worker), model], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True, encoding="utf8",
                                            env=dict(os.environ, PYTHONUTF8="1", NO_PROXY="localhost,127.0.0.1",
                                                     no_proxy="localhost,127.0.0.1"))
                audio, tmp = folder/"slice.wav", folder/"raw.json"
                try:
                    run_ffmpeg(["-y","-accurate_seek","-ss",str(left),"-t",str(right-left),"-i",str(source),
                                "-map","0:a:0","-vn","-af","aresample=16000:async=1:first_pts=0",
                                "-ac","1","-ar","16000",str(audio)])
                    proc.stdin.write(json.dumps([str(audio), str(tmp), lang])+"\n")
                    proc.stdin.flush()
                    if proc.stdout.readline().strip() != "block ready":
                        raise RuntimeError("隔离语音进程中断，已保留完成的分段")
                    records = json.loads(tmp.read_text(encoding="utf8"))
                    write_json(block, {"records":records, "hash":stable_hash(records)})
                finally:
                    # 无论 FFmpeg、隔离进程还是 JSON 解析哪一步失败，都不把临时音频
                    # 留在长任务目录。已写入的 block JSON 仍可供断点续跑复用。
                    audio.unlink(missing_ok=True)
                    tmp.unlink(missing_ok=True)
            cues = split_word_timestamps(global_words(records, left, start, end))
            repairs = [(left+r["start"], left+r["end"]) for r in records if r.get("recovered")]
            for cue in cues:
                if any(a < cue["end"] - .001 and b > cue["start"] + .001 for a, b in repairs):
                    cue["recovered"] = True
            publish(start, end, cues)
    finally:
        if proc:
            try:
                proc.stdin.close()
            except (OSError, ValueError):
                # 子进程提前退出时，关闭管道可能再次抛错，不能覆盖原始失败原因。
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            try:
                proc.stdout.close()
            except (OSError, ValueError):
                pass
