"""仅接受项目内已校验的剪辑脚本，统一画幅、帧率和音轨。"""

import subprocess
from pathlib import Path
from uuid import uuid4

from backend.app.services.media_tools import probe_media, run_ffmpeg
from backend.app.services.subtitle_pipeline import records_to_ass, records_to_srt


def compile_timeline(project, script, output: Path):
    videos = {v.video_id: v for v in project.videos}
    selected = [videos[op["video_id"]] for op in script.clips if op["op"] == "SELECT"]
    trims = [op for op in script.clips if op["op"] == "TRIM"]
    export = script.clips[-1]
    fade = next((op["duration"] for op in script.clips if op["op"] == "CONCAT"), 0)
    audio = not export["mute"] and any(v.metadata.get("has_audio") for v in selected)
    height = int(export["resolution"][:-1])
    width = {480: 854, 720: 1280, 1080: 1920}[height]
    args = ["-n", "-filter_complex_threads", "2"]
    graph = []
    elapsed = 0
    cuts = next((op["cuts"] for op in script.clips if op["op"] == "DELETE_SILENCE"), [])
    for i, (video, trim) in enumerate(zip(selected, trims)):
        start = trim["start_seconds"]
        seconds = trim["end_seconds"] - start
        gaps = [(c["start"], c["end"]) for c in cuts if c["segment"] == i + 1]
        video_select = audio_select = ""
        if gaps:
            # 先统一到 25 fps 再删帧。同一帧号对应 48 kHz 音频的 1920 个采样，
            # 避免在非整数帧率素材上反复 seek 导致每个接缝重新取整。
            spans = [(round((a-start)*25), round((b-a)*25)) for a, b in gaps]
            skip = "+".join(f"between(n,{first},{first+count-1})" for first, count in spans)
            video_select = f",select='not({skip})',setpts=N"
            audio_select = f",asetnsamples=n=1920:p=0,aselect='not({skip})',asetpts=N/SR/TB"
        # 逐输入精确 seek 并重编码，避免完整解码长视频的前缀。
        args += ["-accurate_seek", "-ss", str(start), "-t", str(seconds),
                 "-threads", "2", "-i", str(Path(video.source_path).resolve())]
        graph.append(
            f"[{i}:v:0]setpts=PTS-STARTPTS,fps=25,scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration=0.08,trim=duration={seconds}{video_select},settb=AVTB[v{i}]"
        )
        if audio:
            source = (f"[{i}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad"
                      if video.metadata.get("has_audio") else "anullsrc=r=48000:cl=stereo")
            graph.append(f"{source},atrim=duration={seconds},asetpts=PTS-STARTPTS{audio_select}[a{i}]")
        if i == 0:
            vout, aout = "[v0]", "[a0]"
        else:
            if fade:
                graph.append(f"{vout}[v{i}]xfade=transition=fade:duration={fade}:offset={elapsed-fade:.6f}[cv{i}]")
                if audio:
                    graph.append(f"{aout}[a{i}]acrossfade=d={fade}[ca{i}]")
            else:
                inputs = f"{vout}{aout}[v{i}][a{i}]" if audio else f"{vout}[v{i}]"
                outputs = f"[cv{i}][ca{i}]" if audio else f"[cv{i}]"
                graph.append(f"{inputs}concat=n=2:v=1:a={int(audio)}{outputs}")
            vout, aout = f"[cv{i}]", f"[ca{i}]"
            elapsed -= fade
        elapsed += seconds - sum(b-a for a,b in gaps)
    if script.metadata.get("captions"):
        graph.append(f"{vout}ass={output.stem.split('.')[0]}.ass[captioned]")
        vout = "[captioned]"
    args += ["-filter_complex", ";".join(graph), "-map", vout]
    if audio:
        args += ["-map", aout, "-c:a", "aac", "-b:a", "160k"]
    # 逐段取整及叠化可能多产生一帧，按整条时间轴截断尾部。
    args += ["-t", str(script.metadata["duration"]), "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "19",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    return args


def render_timeline(project, script, root):
    directory = (root / project.project_id).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    partial = directory / f"{token}.partial.mp4"
    output = directory / f"{token}.mp4"
    captions = script.metadata.get("captions", [])
    try:
        if captions:
            output.with_suffix(".ass").write_text(records_to_ass(captions), encoding="utf-8")
            output.with_suffix(".srt").write_text(records_to_srt(captions), encoding="utf-8")
        run_ffmpeg(compile_timeline(project, script, partial), cwd=directory)
        info = probe_media(partial)
        duration = float(info["format"]["duration"])
        if not any(s["codec_type"] == "video" for s in info["streams"]):
            raise ValueError("输出缺少视频轨道")
        for track in info["streams"]:
            if track["codec_type"] in ("audio", "video") and track.get("duration") is not None:
                if abs(float(track["duration"]) - script.metadata["duration"]) > 0.12:
                    raise ValueError("音轨或画面时长与剪辑计划偏差超过 0.12 秒，请核对剪点")
        if abs(duration - script.metadata["duration"]) > 0.12:
            raise ValueError(f"成片时长 {duration:.3f} 秒与计划偏差过大，请检查片段")
        partial.replace(output)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("渲染失败，" + (exc.stderr or "")[-450:]) from exc
    finally:
        partial.unlink(missing_ok=True)
        if not output.exists():
            for suffix in (".ass", ".srt"):
                output.with_suffix(suffix).unlink(missing_ok=True)
    return {"id": token, "duration": duration, "bytes": output.stat().st_size,
            "subtitle_count": len(captions), "audio": any(s["codec_type"] == "audio" for s in info["streams"])}
