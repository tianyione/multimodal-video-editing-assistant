"""FastAPI 最小业务接口。

媒体长任务仍由脚本和任务队列承载，当前接口先提供健康状态、Edit Script
校验和单片段裁剪，便于前端联调和后续扩展。
"""

from dataclasses import asdict
from functools import wraps
from threading import Event, RLock
from typing import Literal
from uuid import uuid4
import re
import os
import shutil
from pathlib import Path
import subprocess

try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import PlainTextResponse
    from fastapi.staticfiles import StaticFiles
except ImportError:  # 允许在尚未安装依赖时导入其余领域模块
    FastAPI = None


def create_app(instruction_provider=None):
    if FastAPI is None:
        raise RuntimeError("尚未安装 FastAPI，当前仅完成项目骨架")

    from backend.app.config import settings
    from backend.app.domain.edit_script import EditScript
    from backend.app.domain.models import Subtitle, TaskStatus
    from backend.app.services.media_tools import probe_media
    from backend.app.services.project_pipeline import assign_transcripts_to_shots, new_project, new_video, process_video
    from backend.app.services.search_pipeline import clip_index_cache_stats, search_project
    from backend.app.services.subtitle_pipeline import records_to_ass, records_to_srt, update_subtitle, validate_subtitles
    from backend.app.services.task_queue import LocalTaskQueue
    from backend.app.storage.project_store import ProjectStore

    data_root = Path(settings.data_root)
    store = ProjectStore(data_root / "projects")
    upload_root = data_root / "uploads"
    processed_root = data_root / "processed"
    clip_provider_error = None
    task_queue = LocalTaskQueue(max_workers=1)
    lock = RLock()
    model_lock = RLock()
    controls = {}
    export_queue = LocalTaskQueue(max_workers=1)

    def serialized(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)
        return guarded

    app = FastAPI(title="音视频剪辑智能助手", version="0.1.0-skeleton")

    @app.get("/health")
    def health_check():
        return {
            "status": "local_pipeline",
            "message": "项目状态、媒体感知、脚本校验和最小渲染接口已启用",
            "visual_provider": settings.visual_provider,
            "cloud_visual_configured": False,
            "asr_mode": "isolated_environment_available" if shutil.which("conda") else "isolated_environment_unavailable",
            "base_asr_runtime": "repaired_verified",
            "clip_enabled": os.getenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0") == "1",
            "clip_provider_error": clip_provider_error,
            "instruction_model": instruction_provider.model if instruction_provider else None,
        }

    @app.get("/search/cache")
    def search_cache_status():
        """返回进程内检索索引缓存状态，供长任务验收和运维观察。"""

        return clip_index_cache_stats()

    def load_project_or_404(project_id: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", project_id):
            raise HTTPException(status_code=404, detail="项目编号无效")
        try:
            return store.load(project_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"项目不存在：{project_id}") from exc

    def load_video_or_404(project_id: str, video_id: str):
        project = load_project_or_404(project_id)
        video = next((item for item in project.videos if item.video_id == video_id), None)
        if video is None:
            raise HTTPException(status_code=404, detail=f"视频不存在：{video_id}")
        return project, video

    @app.post("/projects")
    def create_project(payload: dict):
        project = new_project(str(payload.get("name", "未命名项目")))
        store.save(project)
        return asdict(project)

    @app.get("/projects")
    def list_projects():
        return {"projects": [asdict(project) for project in store.list()]}

    @app.get("/projects/{project_id}")
    def get_project(project_id: str):
        return asdict(load_project_or_404(project_id))

    @app.post("/projects/{project_id}/videos")
    @serialized
    def upload_video(project_id: str, file: UploadFile = File(...), speech: str | None = None):
        project = load_project_or_404(project_id)
        if speech not in (None, "auto", "zh", "en"):
            raise HTTPException(422, "语音语言请选择自动、中文或英文")
        filename = Path(file.filename or "upload.mp4").name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".mkv", ".mov"}:
            raise HTTPException(status_code=400, detail="仅支持 MP4、MKV 和 MOV")
        video = new_video("")
        if speech:
            video.metadata["speech"] = speech
        target_dir = upload_root / project_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{video.video_id}{suffix}"
        with target.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                output.write(chunk)
        try:
            metadata = probe_media(target)
        except (OSError, RuntimeError, ValueError) as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"媒体文件无法读取：{exc}") from exc
        stream = next((item for item in metadata.get("streams", []) if item.get("codec_type") == "video"), None)
        if stream is None:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="文件中没有可读取的视频流")
        video.source_path = str(target)
        video.duration_seconds = float(metadata.get("format", {}).get("duration", 0))
        video.width = int(stream.get("width") or 0)
        video.height = int(stream.get("height") or 0)
        video.metadata.update({"original_filename": filename, "upload_status": "validated", "has_audio": any(item.get("codec_type") == "audio" for item in metadata.get("streams", []))})
        project.videos.append(video)
        store.save(project)
        return {"project_id": project_id, "video": asdict(video)}

    @app.post("/projects/{project_id}/videos/{video_id}/pause")
    def pause_analysis(project_id: str, video_id: str):
        with lock:
            event = controls.get((project_id, video_id))
            if event is None:
                raise HTTPException(409, "暂无可暂停的分段处理")
            event.set()
        return {"status": "pausing"}

    def progressive_speech(pid, vid, video, folder, interval=None):
        from backend.app.services.speech_ranges import append_block, coverage, missing
        from backend.app.services.demand_analysis import edited, attach_text, stream
        if os.getenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR") != "1":
            raise ValueError("请使用工作台启动脚本启用本地识别")
        model = os.getenv("VIDEO_ASSISTANT_ASR_MODEL", "tiny")
        lang = video.metadata.get("speech") or os.getenv("VIDEO_ASSISTANT_ASR_LANGUAGE")
        source = video.metadata.get("source_path") or video.source_path
        stop = Event()
        with lock:
            controls[pid, vid] = stop

        def publish(start, end, records):
            with lock:
                project, current = load_video_or_404(pid, vid)
                if current.source_path != video.source_path:
                    raise ValueError("来源已更改")
                if edited(current) and not coverage(current):
                    raise ValueError("已有人工字幕，保留当前版本")
                if not any(missing(coverage(current), start, end)):
                    return
                append_block(current, start, end, records)
                current.metadata.update(asr_model=Path(model).name, asr_language=lang,
                                        analysis_mode="speech", asr_error=None)
                current.metadata.pop("analysis_error", None)
                attach_text(current)
                store.save(project)
        try:
            if not coverage(video) and (edited(video) or video.subtitles):
                raise ValueError("已有完整转写或人工字幕，保留当前版本")
            if interval is None or any(missing(coverage(video), *interval)):
                options = {"interval": interval} if interval else {}
                stream(source, video.duration_seconds, folder, model, None if lang == "auto" else lang, publish, stop, **options)
            with lock:
                _, current = load_video_or_404(pid, vid)
                return dict(asr_status=current.metadata.get("asr_status"), paused=stop.is_set(),
                            subtitle_count=len(current.subtitles), speech_ranges=coverage(current),
                            speech_until=current.metadata.get("speech_until",0))
        finally:
            with lock:
                controls.pop((pid,vid), None)

    def progressive_visual(pid, vid, video):
        from backend.app.services.demand_analysis import attach_text
        from backend.app.services.visual_blocks import visual_stream
        from backend.app.services.video_type import classify_video_type
        folder = processed_root / pid / vid / "visual" / uuid4().hex
        stop = Event()
        with lock:
            controls[pid,vid] = stop

        def publish(end, shots, paths):
            with lock:
                project, current = load_video_or_404(pid, vid)
                if current.source_path != video.source_path:
                    raise ValueError("来源已更改")
                complete = end >= video.duration_seconds
                if current.metadata.get("visual_until",0) > end or (
                        not complete and current.shots and not current.metadata.get("visual_until")):
                    return
                current.shots = shots
                current.metadata.update(visual_until=end, visual_status="complete" if complete else "partial",
                                        analysis_mode="visual", clip_status="disabled")
                for field in ("clip_image_index_path","clip_text_index_path","clip_index_metadata_path",
                              "shots_path","analysis_error","clip_text_stale"):
                    current.metadata.pop(field,None)
                current.metadata.update(paths)
                if shots:
                    from backend.app.services.shot_pipeline import save_shots
                    current.metadata["shots_path"] = str(save_shots(shots, folder/f"confirmed-{len(shots)}.json"))
                if current.subtitles != video.subtitles:
                    attach_text(current)
                kind = classify_video_type(has_audio=current.metadata.get("has_audio", False),
                                          descriptions=[s.description or "" for s in shots],
                                          transcript=" ".join(c.text for c in current.subtitles))
                current.metadata.update(video_type=kind["label"], video_type_method=kind["method"],
                                        video_type_confidence=kind["confidence"])
                if complete:
                    current.status = TaskStatus.SUCCESS
                store.save(project)
        try:
            return visual_stream(video, folder, publish, stop)
        finally:
            with lock:
                controls.pop((pid,vid),None)

    @app.post("/projects/{project_id}/videos/{video_id}/process")
    def process_project_video(project_id: str, video_id: str, mode: Literal["full", "speech", "visual"] = "full"):
        from backend.app.services.demand_analysis import speech_only, commit_video
        with model_lock:
            with lock:
                project, video = load_video_or_404(project_id, video_id)
                previous = video.subtitles[:]
                source = video.source_path
            try:
                if ((video.duration_seconds or 0) > 90 or video.metadata.get("speech_ranges")) and mode in ("visual", "full"):
                    if mode == "full" and video.metadata.get("has_audio") and (
                            not video.subtitles or video.metadata.get("asr_status") == "partial"):
                        folder = processed_root/project_id/video_id/"speech"
                        result = progressive_speech(project_id,video_id,video,folder)
                        if result.get("paused"):
                            return result
                        _,video = load_video_or_404(project_id,video_id)
                    return progressive_visual(project_id, video_id, video)
                if mode == "speech":
                    folder = processed_root / project_id / video_id / "speech" / uuid4().hex
                    if ((video.duration_seconds or 0) > 60 or video.metadata.get("speech_ranges")) and video.metadata.get("has_audio"):
                        return progressive_speech(project_id, video_id, video, folder.parent)
                    result = speech_only(video, folder)
                elif mode == "visual":
                    result = process_video(project, video, processed_root, visual_only=True)
                else:
                    result = process_video(project, video, processed_root)
            except (OSError, RuntimeError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
                with lock:
                    current, latest = load_video_or_404(project_id, video_id)
                    latest.metadata["analysis_error"] = str(exc)
                    if latest.status != TaskStatus.SUCCESS and mode == "full":
                        latest.status = TaskStatus.FAILED
                    store.save(current)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            with lock:
                current, latest = load_video_or_404(project_id, video_id)
                if latest.source_path != source:
                    raise HTTPException(409, "来源已更改，请重新分析")
                current.videos[current.videos.index(latest)] = commit_video(latest, video, previous, mode)
                store.save(current)
            return result

    @app.post("/projects/{project_id}/videos/{video_id}/process/async", status_code=202)
    def process_project_video_async(project_id: str, video_id: str,
                                    mode: Literal["full", "speech", "visual"] = "full",
                                    start_seconds: float | None = None, end_seconds: float | None = None):
        """把媒体处理加入单 worker 队列，立即返回任务编号。"""

        _, video = load_video_or_404(project_id, video_id)
        interval = None
        if start_seconds is not None or end_seconds is not None:
            if (mode != "speech" or start_seconds is None or end_seconds is None
                    or not 0 <= start_seconds < end_seconds <= (video.duration_seconds or 0)
                    or end_seconds - start_seconds < .08 - 1e-6):
                raise HTTPException(422, "仅语音任务可指定有效的起止区间")
            if not video.metadata.get("has_audio"):
                raise HTTPException(422, "当前素材没有音轨")
            interval = (start_seconds, end_seconds)

        def run_task():
            if interval:
                with model_lock:
                    _, latest = load_video_or_404(project_id, video_id)
                    if latest.source_path != video.source_path:
                        raise ValueError("来源已更改")
                    folder = processed_root / project_id / video_id / "speech"
                    return progressive_speech(project_id, video_id, latest, folder, interval=interval)
            return process_project_video(project_id, video_id, mode)

        task = task_queue.submit(f"process_video:{project_id}:{video_id}", run_task)
        return {"task_id": task.task_id, "status": task.status, "progress": task.progress, "task_type": task.task_type}

    @app.post("/projects/{project_id}/plan/prepare")
    def prepare_caption_range(project_id: str, payload: dict):
        """只为显式单区间补转写，其他指令继续走常规计划。"""
        from backend.app.services.speech_ranges import coverage, missing
        from backend.app.services.studio_plan import parse_instruction, make_script
        project = load_project_or_404(project_id)
        if len(project.videos) != 1:
            return {}
        video = project.videos[0]
        if video.metadata.get("asr_status") != "partial" and (
                video.subtitles or video.metadata.get("asr_status") in
                ("success_isolated_environment", "imported_external_result")):
            return {}
        try:
            plan = parse_instruction(project, str(payload.get("instruction", "")),
                                     lambda query: [], defer_captions=True)
            make_script(project, plan.model_copy(update={"subtitles": False, "remove_pauses": False}))
        except ValueError:
            return {}
        part = plan.segments[0]
        if len(plan.segments) != 1 or not any(missing(coverage(video), part.start, part.end)):
            return {}
        return process_project_video_async(project_id, video.video_id, "speech", part.start, part.end)

    @app.get("/tasks/{task_id}")
    def get_task(task_id: str):
        task = task_queue.get(task_id) or export_queue.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{task_id}")
        return asdict(task)

    @app.get("/projects/{project_id}/videos/{video_id}/shots")
    def list_shots(project_id: str, video_id: str):
        _, video = load_video_or_404(project_id, video_id)
        return {"video_id": video_id, "shots": [asdict(shot) for shot in video.shots]}

    @app.get("/projects/{project_id}/videos/{video_id}/status")
    def video_status(project_id: str, video_id: str):
        """返回可供前端轮询的处理状态和阶段进度。"""

        _, video = load_video_or_404(project_id, video_id)
        manifest_path = video.metadata.get("artifact_manifest_path")
        stages = []
        if manifest_path and Path(manifest_path).exists():
            import json

            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            stages = manifest.get("stages", [])
        terminal = {"success", "skipped", "disabled", "unavailable", "skipped_no_audio", "pending_isolated_environment", "failed_isolated_environment"}
        finished_count = sum(stage.get("status") in terminal for stage in stages)
        progress = 100 if video.status == TaskStatus.SUCCESS else round(100 * finished_count / max(1, len(stages)))
        current_stage = stages[-1].get("name") if stages else "pending"
        return {
            "project_id": project_id,
            "video_id": video_id,
            "status": video.status.value,
            "progress": progress,
            "current_stage": current_stage,
            "stages": stages,
            "shot_count": len(video.shots),
            "subtitle_count": len(video.subtitles),
            "asr_status": video.metadata.get("asr_status", "not_started"),
            "clip_status": video.metadata.get("clip_status", "disabled"),
            "preflight_valid": video.metadata.get("preflight_valid"),
        }

    @app.get("/projects/{project_id}/videos/{video_id}/artifacts")
    def list_video_artifacts(project_id: str, video_id: str):
        """返回本次处理的产物契约和预检报告。"""

        _, video = load_video_or_404(project_id, video_id)
        manifest_path = video.metadata.get("artifact_manifest_path")
        preflight_path = video.metadata.get("preflight_report_path")
        experiment_path = video.metadata.get("experiment_record_path")
        manifest = None
        preflight = None
        experiment = None
        if manifest_path and Path(manifest_path).exists():
            import json

            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if preflight_path and Path(preflight_path).exists():
            import json

            preflight = json.loads(Path(preflight_path).read_text(encoding="utf-8"))
        if experiment_path and Path(experiment_path).exists():
            import json

            experiment = json.loads(Path(experiment_path).read_text(encoding="utf-8"))
        return {
            "video_id": video_id,
            "run_id": video.metadata.get("run_id"),
            "cache_key": video.metadata.get("cache_key"),
            "manifest": manifest,
            "preflight": preflight,
            "experiment": experiment,
        }

    def sync_transcripts(video, records):
        assign_transcripts_to_shots(video.shots, records)
        video.metadata.update(subtitle_count=len(records), clip_text_stale=True)
        if video.metadata.get("shots_path"):
            from backend.app.services.shot_pipeline import save_shots
            save_shots(video.shots, video.metadata["shots_path"])

    @app.get("/projects/{project_id}/videos/{video_id}/subtitles")
    def list_subtitles(project_id: str, video_id: str):
        _, video = load_video_or_404(project_id, video_id)
        return {"video_id": video_id, "status": video.metadata.get("asr_status", "not_started"), "subtitles": [asdict(item) for item in video.subtitles]}

    @app.post("/projects/{project_id}/videos/{video_id}/subtitles/import")
    @serialized
    def import_subtitles(project_id: str, video_id: str, payload: dict):
        project, video = load_video_or_404(project_id, video_id)
        records = payload.get("records")
        if not isinstance(records, list):
            raise HTTPException(status_code=422, detail="records 必须是数组")
        issues = validate_subtitles(records, video.duration_seconds)
        if issues:
            raise HTTPException(status_code=400, detail="；".join(issues))
        store.snapshot(project, reason=f"before_subtitles_import:{video_id}")
        imported: list[Subtitle] = []
        for index, record in enumerate(records, start=1):
            imported.append(
                Subtitle(
                    subtitle_id=f"sub_{index:04d}",
                    text=str(record["text"]).strip(),
                    start_seconds=float(record["start"]),
                    end_seconds=float(record["end"]),
                    style=str(record.get("style", "default")),
                    words=list(record.get("words", [])),
                )
            )
        video.subtitles = imported
        sync_transcripts(video, records)
        video.metadata["asr_status"] = "imported_external_result"
        for key in ("speech_until", "speech_ranges", "speech_recovery_ranges"):
            video.metadata.pop(key, None)
        store.save(project)
        return {"video_id": video_id, "status": video.metadata["asr_status"], "subtitles": [asdict(item) for item in imported]}

    @app.post("/projects/{project_id}/videos/{video_id}/transcribe")
    @serialized
    def transcribe_video(project_id: str, video_id: str):
        project, video = load_video_or_404(project_id, video_id)
        if video.metadata.get("has_audio") is False:
            video.metadata["asr_status"] = "skipped_no_audio"
            store.save(project)
            return {"video_id": video_id, "status": "skipped_no_audio", "message": "未检测到有效音频"}
        import os

        if os.getenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR", "0") == "1":
            from backend.app.services.isolated_asr import run_isolated_asr

            try:
                language = video.metadata.get("speech", os.getenv("VIDEO_ASSISTANT_ASR_LANGUAGE"))
                records = run_isolated_asr(video.source_path, processed_root / project_id / video_id / "asr",
                                           model=os.getenv("VIDEO_ASSISTANT_ASR_MODEL", "tiny"),
                                           language=None if language == "auto" else language or None)
                video.subtitles = [
                    Subtitle(
                        subtitle_id=f"sub_{index:04d}",
                        text=str(record["text"]),
                        start_seconds=float(record["start"]),
                        end_seconds=float(record["end"]),
                        words=list(record.get("words", [])),
                    )
                    for index, record in enumerate(records, start=1)
                ]
                sync_transcripts(video, records)
                video.metadata["asr_status"] = "success_isolated_environment"
                video.metadata["subtitle_count"] = len(video.subtitles)
                video.metadata["asr_transcript_path"] = str(processed_root / project_id / video_id / "asr" / "transcript.json")
                video.metadata["asr_subtitle_path"] = str(processed_root / project_id / video_id / "asr" / "subtitle.srt")
                store.save(project)
                return {"video_id": video_id, "status": video.metadata["asr_status"], "segments": len(records)}
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                video.metadata["asr_status"] = "failed_isolated_environment"
                store.save(project)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        video.metadata["asr_status"] = "pending_isolated_environment"
        store.save(project)
        return {"video_id": video_id, "status": "pending_isolated_environment", "message": "设置 VIDEO_ASSISTANT_RUN_ISOLATED_ASR=1 后，接口会通过 video-assistant-asr 隔离环境运行 Faster-Whisper。"}

    @app.put("/projects/{project_id}/videos/{video_id}/subtitles/{subtitle_id}")
    @serialized
    def edit_subtitle(project_id: str, video_id: str, subtitle_id: str, payload: dict):
        project, video = load_video_or_404(project_id, video_id)
        index = next((i for i, item in enumerate(video.subtitles) if item.subtitle_id == subtitle_id), None)
        if index is None:
            raise HTTPException(status_code=404, detail=f"字幕不存在：{subtitle_id}")
        store.snapshot(project, reason=f"before_subtitle_edit:{video_id}:{subtitle_id}")
        records = [
            {"start": item.start_seconds, "end": item.end_seconds, "text": item.text, "words": item.words}
            for item in video.subtitles
        ]
        try:
            records = update_subtitle(
                records,
                index,
                text=payload.get("text"),
                start=payload.get("start_seconds"),
                end=payload.get("end_seconds"),
            )
            issues = validate_subtitles(records, video.duration_seconds)
            if issues:
                raise ValueError("；".join(issues))
        except (IndexError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for item, record in zip(video.subtitles, records):
            item.words = record["words"]
            item.text = record["text"]
            item.start_seconds = float(record["start"])
            item.end_seconds = float(record["end"])
        video.metadata["subtitle_edit_status"] = "saved"
        sync_transcripts(video, records)
        store.save(project)
        return {"video_id": video_id, "subtitles": [asdict(item) for item in video.subtitles]}

    @app.get("/projects/{project_id}/videos/{video_id}/subtitles/export")
    def export_subtitles(project_id: str, video_id: str, format: str = "srt"):
        _, video = load_video_or_404(project_id, video_id)
        records = [{"start": item.start_seconds, "end": item.end_seconds, "text": item.text} for item in video.subtitles]
        issues = validate_subtitles(records)
        if issues:
            raise HTTPException(status_code=400, detail="；".join(issues))
        if format.lower() == "ass":
            return PlainTextResponse(records_to_ass(records), media_type="text/x-ass")
        if format.lower() == "srt":
            return PlainTextResponse(records_to_srt(records), media_type="application/x-subrip")
        raise HTTPException(status_code=400, detail="字幕格式仅支持 srt 或 ass")

    @app.post("/projects/{project_id}/search")
    @serialized
    def search(project_id: str, payload: dict):
        project = load_project_or_404(project_id)
        return run_search(project, payload)

    def run_search(project, payload, provider=None):
        nonlocal clip_provider_error
        query = str(payload.get("query", "")).strip()
        if not query:
            raise HTTPException(status_code=422, detail="query 不能为空")
        limit = int(payload.get("top_k", 5))
        category = payload.get("video_type")
        if os.getenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0") == "1" and any(
            v.metadata.get("clip_image_index_path") for v in project.videos
        ):
            from backend.app.services.clip_embedding import build_clip_provider
            try:
                if not model_lock.acquire(blocking=False):
                    return search_project(project, query, limit, category)
                try:
                    result = search_project(project, query, limit, category, provider or build_clip_provider())
                finally:
                    model_lock.release()
                clip_provider_error = None
                return result
            except (OSError, RuntimeError, ValueError) as exc:
                clip_provider_error = str(exc)
        return search_project(project, query, limit, category)

    @app.post("/projects/{project_id}/scripts")
    @serialized
    def save_script(project_id: str, payload: dict):
        project = load_project_or_404(project_id)
        script = EditScript.from_dict(payload.get("script", payload))
        store.snapshot(project, reason=f"before_script_save:{project_id}")
        project.edit_scripts.append(script.to_dict())
        store.save(project)
        return {"project_id": project_id, "version": script.version, "script": script.to_dict()}

    @app.get("/projects/{project_id}/scripts")
    def list_scripts(project_id: str):
        project = load_project_or_404(project_id)
        return {"project_id": project_id, "scripts": project.edit_scripts}

    @app.post("/scripts/validate")
    def validate_script(payload: dict):
        from backend.app.domain.edit_script import EditScript
        from backend.app.services.edit_validation import validate_edit_script

        script = EditScript.from_dict(payload.get("script", payload))
        result = validate_edit_script(script, payload.get("source_duration"))
        return {
            "valid": result.valid,
            "issues": [issue.__dict__ for issue in result.issues],
            "script": script.to_dict(),
        }

    @app.post("/scripts/compile")
    def compile_script(payload: dict):
        from backend.app.services.edit_compiler import EditCompileError, compile_edit_script

        required = {"script", "source", "target"}
        missing = sorted(required - payload.keys())
        if missing:
            raise HTTPException(status_code=422, detail=f"缺少字段：{', '.join(missing)}")
        try:
            args = compile_edit_script(
                payload["script"],
                payload["source"],
                payload["target"],
                shots=payload.get("shots"),
            )
        except (EditCompileError, FileNotFoundError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "compiled", "args": args}

    @app.post("/scripts/render")
    def render_script(payload: dict):
        from backend.app.services.render_pipeline import render_edit_script

        required = {"script", "source", "target"}
        missing = sorted(required - payload.keys())
        if missing:
            raise HTTPException(status_code=422, detail=f"缺少字段：{', '.join(missing)}")
        try:
            return render_edit_script(
                payload["script"],
                payload["source"],
                payload["target"],
                shots=payload.get("shots"),
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/visual/describe")
    def describe_visuals(payload: dict):
        from backend.app.services.visual_describer import build_visual_describer

        frame_paths = payload.get("frame_paths")
        if not isinstance(frame_paths, list) or not frame_paths:
            raise HTTPException(status_code=422, detail="frame_paths 必须是非空数组")
        try:
            descriptions = build_visual_describer().describe(frame_paths)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "provider": "local_rule_fallback",
            "descriptions": [item.__dict__ for item in descriptions],
        }

    @app.post("/render/trim")
    def render_trim_endpoint(payload: dict):
        from backend.app.services.render_pipeline import render_trim

        required = {"source", "target", "start_seconds", "end_seconds"}
        missing = sorted(required - payload.keys())
        if missing:
            raise HTTPException(status_code=422, detail=f"缺少字段：{', '.join(missing)}")
        try:
            target = render_trim(
                payload["source"],
                payload["target"],
                float(payload["start_seconds"]),
                float(payload["end_seconds"]),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "success", "target": str(target)}

    from backend.app.studio import install_studio
    install_studio(app, data_root, store, load_project_or_404, load_video_or_404,
                   run_search, export_queue, lock, instruction_provider)

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app() if FastAPI is not None else None
