"""任务只更新自己负责的素材，耗时计算在项目写锁之外。"""

import os
from pathlib import Path

from backend.app.domain.models import Subtitle
from backend.app.services.isolated_asr import run_isolated_asr
from backend.app.services.speech_blocks import stream
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.project_pipeline import assign_transcripts_to_shots


def edited(video):
    return (video.metadata.get("subtitle_edit_status") == "saved" or
            video.metadata.get("asr_status") == "imported_external_result")


def attach_text(video):
    assign_transcripts_to_shots(video.shots, [
        dict(start=c.start_seconds, end=c.end_seconds, text=c.text) for c in video.subtitles])
    video.metadata.update(subtitle_count=len(video.subtitles), clip_text_stale=True)


def speech_only(video, directory):
    if not video.metadata.get("has_audio"):
        video.metadata["asr_status"] = "skipped_no_audio"
    elif not edited(video):
        if os.getenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR") != "1":
            raise ValueError("语音识别未启用，请使用工作台启动脚本")
        directory.mkdir(parents=True, exist_ok=True)
        audio = directory / "speech.wav"
        source = video.metadata.get("source_path") or video.source_path
        run_ffmpeg(["-y", "-i", source, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", str(audio)])
        lang = video.metadata.get("speech") or os.getenv("VIDEO_ASSISTANT_ASR_LANGUAGE") or None
        model = os.getenv("VIDEO_ASSISTANT_ASR_MODEL", "tiny")
        records = run_isolated_asr(audio, directory, model=model, language=None if lang == "auto" else lang)
        video.subtitles = [Subtitle(f"sub_{i:04d}", c["text"], c["start"], c["end"],
                                    words=c.get("words", [])) for i, c in enumerate(records, 1)]
        video.metadata.update(asr_status="success_isolated_environment", asr_model=Path(model).name,
                              asr_language=lang, asr_error=None, asr_transcript_path=str(directory/"transcript.json"))
        attach_text(video)
    return {"video_id": video.video_id, "asr_status": video.metadata.get("asr_status"),
            "subtitle_count": len(video.subtitles)}


def commit_video(latest, computed, previous, mode):
    """合并期间以用户原片和手改字幕为准，保留同期新增的导出和版本。"""
    if latest.metadata.get("upload_status") == "validated":
        computed.source_path = latest.source_path
        computed.duration_seconds = latest.duration_seconds
    if mode == "visual" or latest.subtitles != previous or edited(latest):
        computed.subtitles = latest.subtitles
        for key in (*[k for k in computed.metadata if k.startswith("asr_")], "subtitle_edit_status"):
            computed.metadata.pop(key, None)
        computed.metadata.update({k:v for k,v in latest.metadata.items()
                                  if k.startswith("asr_") or k == "subtitle_edit_status"})
        if latest.subtitles != previous or edited(latest):
            attach_text(computed)
    if mode == "full" and not edited(latest):
        computed.metadata.pop("speech_until", None)
    computed.metadata["analysis_mode"] = mode
    computed.metadata.pop("analysis_error", None)
    return computed
