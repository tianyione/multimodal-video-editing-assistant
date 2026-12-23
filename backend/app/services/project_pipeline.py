"""项目和视频处理服务。

该服务把已有的媒体感知函数串成一个可由 API 调用的同步小样本流程。
正式部署时可以把 `process_video` 放入任务队列，领域状态和结果文件格式保持不变。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from backend.app.domain.models import Project, Shot, Subtitle, TaskStatus, Video
from backend.app.services.artifact_contracts import (
    artifact_info,
    build_cache_key,
    build_experiment_record,
    build_manifest,
    build_preflight_report,
    installed_version,
    new_run_id,
    sha256_file,
    write_json,
)
from backend.app.services.clip_embedding import EmbeddingUnavailableError, build_clip_provider
from backend.app.services.index_pipeline import build_clip_indices, build_faiss_index
from backend.app.services.isolated_asr import run_isolated_asr
from backend.app.services.media_tools import find_executable, probe_media
from backend.app.services.stage_cache import StageCache, asr_version, file_version
from backend.app.services.shot_pipeline import (
    build_shots,
    detect_pyscenedetect,
    detect_transnet,
    extract_representative_frames,
    merge_boundaries,
    refine_boundaries,
    normalize_video,
    save_shots,
)
from backend.app.services.visual_describer import build_visual_describer
from backend.app.services.video_type import classify_video_type


def new_project(name: str) -> Project:
    return Project(project_id=uuid.uuid4().hex[:12], name=name.strip() or "未命名项目")


def new_video(source_path: str) -> Video:
    return Video(video_id=uuid.uuid4().hex[:12], source_path=source_path, status=TaskStatus.PENDING)


def assign_transcripts_to_shots(shots: list[Shot], records: list[dict]) -> None:
    """把带时间戳的 ASR 片段按最大时间重叠聚合到镜头文本表示。"""

    grouped: list[list[str]] = [[] for _ in shots]
    for record in records:
        text = str(record.get("text", "")).strip()
        if not text:
            continue
        start = float(record.get("start", 0))
        end = float(record.get("end", start))
        overlaps = []
        for index, shot in enumerate(shots):
            overlap = min(end, shot.end_seconds) - max(start, shot.start_seconds)
            if overlap > 0:
                overlaps.append((overlap, index))
        if overlaps:
            # 跨边界的字幕只归入重叠最长的镜头，避免检索文本重复计分。
            _, target_index = sorted(overlaps, key=lambda item: (-round(item[0], 6), item[1]))[0]
            grouped[target_index].append(text)
    for shot, pieces in zip(shots, grouped):
        shot.transcript = " ".join(pieces) or None


def process_video(project: Project, video: Video, output_root: str | Path, *, visual_only=False) -> dict:
    """执行归一化、双路切分、代表帧、规则描述和 FAISS 工程索引。"""

    started = time.perf_counter()
    source = Path(video.metadata.get("source_path") or video.source_path)
    if not source.exists():
        video.status = TaskStatus.FAILED
        raise FileNotFoundError(source)
    run_id = new_run_id()
    source_hash = sha256_file(source)
    same_source = video.metadata.get("source_sha256", source_hash) == source_hash
    target_dir = Path(output_root) / project.project_id / video.video_id
    if (target_dir / "normalized.mp4").exists():
        target_dir = target_dir / run_id
    target_dir.mkdir(parents=True, exist_ok=True)
    video.status = TaskStatus.RUNNING
    video.metadata.update(
        {
            "schema_version": "0.2",
            "run_id": run_id,
            "source_sha256": source_hash,
            "run_started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    if not same_source:
        video.subtitles = []
        video.metadata.pop("subtitle_edit_status", None)
    stages: list[dict] = []
    stage_started = time.perf_counter()
    normalized = target_dir / "normalized.mp4"
    cache = StageCache(output_root, target_dir, source_hash)
    normalization = ["h264-veryfast-yuv420p-aac16k-v1", file_version(find_executable("ffmpeg"))]
    if not cache.restore("normalize", normalization, ["normalized.mp4"]):
        normalize_video(source, normalized)
        cache.remember("normalize", normalization, ["normalized.mp4"])
    media_hash = sha256_file(normalized)
    stages.append({"name": "normalize", "status": "success", "elapsed_seconds": round(time.perf_counter() - stage_started, 3)})
    metadata = probe_media(normalized)
    stream = next(item for item in metadata.get("streams", []) if item.get("codec_type") == "video")
    fps_num, fps_den = (int(part) for part in stream.get("r_frame_rate", "25/1").split("/"))
    fps = fps_num / fps_den
    duration = float(metadata.get("format", {}).get("duration", 0))
    total_frames = max(1, int(round(duration * fps)))
    stage_started = time.perf_counter()
    detection_key = [media_hash, installed_version("transnetv2-pytorch"), installed_version("scenedetect"),
                     sha256_file(Path(__file__).with_name("shot_pipeline.py"))]
    detection_path = target_dir / "shot_detection.json"
    if cache.restore("shot_detection", detection_key, [detection_path.name]):
        detection = json.loads(detection_path.read_text(encoding="utf8"))
        transnet, pyscene = detection["transnet"], detection["pyscenedetect"]
        raw, boundaries = detection["merged"], detection["refined"]
    else:
        transnet = detect_transnet(normalized)
        pyscene = detect_pyscenedetect(normalized)
        raw = merge_boundaries(transnet, pyscene)
        boundaries, decisions = refine_boundaries(normalized, raw, total_frames, fps)
        write_json(detection_path, {
            "transnet": transnet, "pyscenedetect": pyscene, "fps": fps,
            "merged": raw, "refined": boundaries, "decisions": decisions,
        })
        cache.remember("shot_detection", detection_key, [detection_path.name])
    shots = build_shots(boundaries, total_frames, fps)
    if shots:
        shots[-1].end_seconds = duration
    stages.append(
        {
            "name": "shot_detection",
            "status": "success",
            "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
            "transnet_count": len(transnet),
            "pyscenedetect_count": len(pyscene),
            "merged_boundary_count": len(raw),
            "refined_boundary_count": len(boundaries),
        }
    )
    stage_started = time.perf_counter()
    frame_key = [detection_key, boundaries]
    frame_names = ["frame_stats.json"] + [f"frames/{s.shot_id}.jpg" for s in shots]
    if cache.restore("representative_frames", frame_key, frame_names):
        stats = json.loads((target_dir / "frame_stats.json").read_text(encoding="utf8"))
        for shot in shots:
            shot.representative_frame = str(target_dir / "frames" / f"{shot.shot_id}.jpg")
            shot.metadata.update(stats[shot.shot_id])
    else:
        extract_representative_frames(normalized, shots, target_dir / "frames")
        if all(s.representative_frame for s in shots):
            write_json(target_dir / "frame_stats.json", {s.shot_id: s.metadata for s in shots})
            cache.remember("representative_frames", frame_key, frame_names)
    stages.append(
        {
            "name": "representative_frames",
            "status": "success",
            "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
            "frame_count": sum(1 for shot in shots if shot.representative_frame),
        }
    )
    stage_started = time.perf_counter()
    describer = build_visual_describer()
    frame_shots = [shot for shot in shots if shot.representative_frame]
    descriptions = describer.describe([shot.representative_frame for shot in frame_shots])
    for shot, description in zip(frame_shots, descriptions):
        shot.description = description.text
        shot.metadata["visual_provider"] = description.provider
        shot.metadata["visual_confidence"] = description.confidence
    stages.append(
        {
            "name": "visual_description",
            "status": "success",
            "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
            "provider": describer.provider,
            "frame_count": len(descriptions),
        }
    )
    has_audio = any(item.get("codec_type") == "audio" for item in metadata.get("streams", []))
    asr_status = "skipped_no_audio"
    asr_error = None
    asr_records: list[dict] = []
    asr_model = os.getenv("VIDEO_ASSISTANT_ASR_MODEL", "tiny")
    asr_language = video.metadata.get("speech", os.getenv("VIDEO_ASSISTANT_ASR_LANGUAGE")) or None
    if asr_language == "auto":
        asr_language = None
    asr_stage_started = time.perf_counter()
    # 重试分析时优先保留当前项目的校订文本，不将它发布到共享的原始转写缓存。
    if same_source and (video.metadata.get("subtitle_edit_status") == "saved"
            or video.metadata.get("asr_status") == "imported_external_result"):
        asr_status = ("imported_external_result" if video.metadata.get("asr_status") == "imported_external_result"
                      else "edited")
        asr_records = [dict(start=s.start_seconds, end=s.end_seconds, text=s.text) for s in video.subtitles]
        assign_transcripts_to_shots(shots, asr_records)
    elif visual_only:
        asr_status = "skipped_visual_only"
        assign_transcripts_to_shots(shots, [dict(start=c.start_seconds, end=c.end_seconds, text=c.text)
                                            for c in video.subtitles])
    elif has_audio:
        if os.getenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR", "0") == "1":
            try:
                asr_key = [media_hash, asr_version(asr_model, asr_language)]
                asr_files = ["asr/transcript.json", "asr/subtitle.srt"]
                if cache.restore("asr_subtitles", asr_key, asr_files):
                    asr_records = json.loads((target_dir / asr_files[0]).read_text(encoding="utf8"))
                else:
                    asr_records = run_isolated_asr(normalized, target_dir / "asr",
                                                   model=asr_model, language=asr_language)
                    cache.remember("asr_subtitles", asr_key, asr_files)
                video.subtitles = [
                    Subtitle(
                        subtitle_id=f"sub_{index:04d}",
                        text=str(record.get("text", "")).strip(),
                        start_seconds=float(record["start"]),
                        end_seconds=float(record["end"]),
                        words=list(record.get("words", [])),
                    )
                    for index, record in enumerate(asr_records, start=1)
                    if str(record.get("text", "")).strip()
                ]
                assign_transcripts_to_shots(shots, asr_records)
                asr_status = "success_isolated_environment"
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                asr_status = "failed_isolated_environment"
                asr_error = f"{type(exc).__name__}: {exc}"
        else:
            asr_status = "pending_isolated_environment"
    stages.append(
        {
            "name": "asr_subtitles",
            "status": asr_status,
            "elapsed_seconds": round(time.perf_counter() - asr_stage_started, 3),
            "model": asr_model if has_audio else None,
            "language": asr_language,
            "segment_count": len(asr_records),
            "error": asr_error,
        }
    )
    shots_path = save_shots(shots, target_dir / "shots.json")
    frame_paths = [shot.representative_frame for shot in shots if shot.representative_frame]
    stage_started = time.perf_counter()
    index_path = build_faiss_index(frame_paths, target_dir / "frames.faiss") if frame_paths else None
    stages.append(
        {
            "name": "vector_index",
            "status": "success" if index_path else "skipped",
            "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
            "provider": "color_histogram_engine_smoke",
            "frame_count": len(frame_paths),
        }
    )
    type_result = classify_video_type(
        has_audio=has_audio,
        descriptions=[shot.description or "" for shot in shots],
        transcript=" ".join(shot.transcript or "" for shot in shots),
    )
    clip_result = None
    clip_status = "disabled"
    clip_error = None
    if os.getenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0") == "1" and frame_paths:
        stage_started = time.perf_counter()
        try:
            clip_provider = build_clip_provider()
            texts = [" ".join(item for item in [s.description, s.transcript] if item) for s in frame_shots]
            ids = [s.shot_id for s in frame_shots]
            clip_key = [clip_provider.metadata, file_version(clip_provider.metadata.get("checkpoint_path") or ""),
                        ids, texts, [sha256_file(path) for path in frame_paths]]
            clip_files = ["clip_image.faiss", "clip_text.faiss", "clip_index_metadata.json"]
            if cache.restore("clip_embedding", clip_key, clip_files):
                image, text, info = (target_dir / name for name in clip_files)
                clip_result = dict(image_index_path=str(image), text_index_path=str(text), metadata_path=str(info),
                                   metadata=json.loads(info.read_text(encoding="utf8")))
            else:
                clip_result = build_clip_indices(frame_paths, texts, target_dir, clip_provider, record_ids=ids)
                cache.remember("clip_embedding", clip_key, clip_files)
            for row, shot in enumerate(frame_shots):
                shot.metadata["clip_index_row"] = row
            video.metadata.pop("clip_text_stale", None)
            clip_status = "success"
            stages.append(
                {
                    "name": "clip_embedding",
                    "status": "success",
                    "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
                    "provider": clip_result["metadata"]["provider"],
                    "frame_count": len(frame_paths),
                }
            )
        except (EmbeddingUnavailableError, OSError, RuntimeError, ValueError) as exc:
            clip_status = "unavailable"
            clip_error = f"{type(exc).__name__}: {exc}"
            stages.append(
                {
                    "name": "clip_embedding",
                    "status": "unavailable",
                    "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
                    "error": clip_error,
                }
            )
    else:
        stages.append(
            {
                "name": "clip_embedding",
                "status": "disabled",
                "elapsed_seconds": 0.0,
                "message": "设置 VIDEO_ASSISTANT_ENABLE_CLIP=1 后运行正式 CLIP 编码",
            }
        )
    cache_key = build_cache_key(
        source_hash=source_hash,
        stage="perception",
        parameters={
            "representative_frames_per_shot": 3,
            "refinement": "short-v1",
            "detectors": ["transnetv2", "pyscenedetect"],
            "asr_model": asr_model if has_audio else None,
            "asr_language": asr_language if has_audio else None,
            "asr_enabled": os.getenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR", "0") == "1",
        },
        model_version=(
            f"transnetv2-pytorch-{installed_version('transnetv2-pytorch')}"
            f"|scenedetect-{installed_version('scenedetect')}"
            f"|clip-{clip_status}-"
            f"{clip_result['metadata']['provider'].get('model_name', 'none') if clip_result else 'none'}"
        ),
    )
    video.source_path = str(normalized)
    video.duration_seconds = duration
    video.width = int(stream.get("width") or 0)
    video.height = int(stream.get("height") or 0)
    video.fps = fps
    video.shots = shots
    video.status = TaskStatus.SUCCESS
    elapsed_seconds = round(time.perf_counter() - started, 3)
    video.metadata.update(
        {
            "cache_hits": cache.hits,
            "source_path": str(source),
            "normalized_path": str(normalized),
            "shots_path": str(shots_path),
            "shot_detection_path": str(detection_path),
            "index_path": str(index_path) if index_path else None,
            "clip_image_index_path": clip_result["image_index_path"] if clip_result else None,
            "clip_text_index_path": clip_result["text_index_path"] if clip_result else None,
            "clip_index_metadata_path": clip_result["metadata_path"] if clip_result else None,
            "has_audio": has_audio,
            "asr_status": asr_status,
            "asr_error": asr_error,
            "asr_language": asr_language,
            "asr_model": Path(asr_model).name if has_audio else None,
            "subtitle_count": len(video.subtitles),
            "visual_provider": describer.provider,
            "visual_status": "local_fallback",
            "video_type": type_result["label"],
            "video_type_confidence": type_result["confidence"],
            "video_type_method": type_result["method"],
            "cache_key": cache_key,
            "elapsed_seconds": elapsed_seconds,
        }
    )
    artifacts = [
        artifact_info(normalized, kind="normalized_video"),
        artifact_info(detection_path, kind="shot_detection"),
        artifact_info(shots_path, kind="shots_json"),
        artifact_info(target_dir / "frames", kind="representative_frames"),
    ]
    if asr_status == "success_isolated_environment":
        for path, kind in (
            (target_dir / "asr" / "transcript.json", "asr_transcript"),
            (target_dir / "asr" / "subtitle.srt", "subtitle_srt"),
        ):
            if path.exists():
                artifacts.append(artifact_info(path, kind=kind))
    if index_path:
        artifacts.append(artifact_info(index_path, kind="vector_index"))
    for stage in stages:
        stage["cache_hit"] = stage["name"] in cache.hits
    manifest = build_manifest(
        project_id=project.project_id,
        video_id=video.video_id,
        run_id=run_id,
        source_path=source,
        source_hash=source_hash,
        stages=stages,
        artifacts=artifacts,
        metadata={
            "duration_seconds": duration,
            "fps": fps,
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "has_audio": has_audio,
            "asr_status": asr_status,
            "asr_error": asr_error,
            "visual_provider": describer.provider,
            "video_type": type_result["label"],
            "cache_key": cache_key,
            "clip_status": clip_status,
            "clip_error": clip_error,
        },
    )
    manifest_path = write_json(target_dir / "artifact_manifest.json", manifest)
    experiment_record = build_experiment_record(
        project_id=project.project_id,
        video_id=video.video_id,
        run_id=run_id,
        data_role="engineering_development_sample",
        observed={
            "duration_seconds": duration,
            "elapsed_seconds": elapsed_seconds,
            "cache_hits": cache.hits,
            "shot_count": len(shots),
            "transnet_count": len(transnet),
            "pyscenedetect_count": len(pyscene),
            "representative_frame_count": len(frame_paths),
            "has_audio": has_audio,
            "asr_status": asr_status,
            "subtitle_count": len(video.subtitles),
            "visual_provider": describer.provider,
            "index_provider": "color_histogram_engine_smoke",
            "clip_status": clip_status,
        },
        notes=[
            "该记录用于工程复核，不填写边界 F1、字错率、Top-5 命中率或吞吐达标结论",
            "当前视觉描述和索引仍是开发期降级实现",
            "ASR 只有在显式设置 VIDEO_ASSISTANT_RUN_ISOLATED_ASR=1 时才会加入处理流程",
        ],
    )
    experiment_path = write_json(target_dir / "experiment_record.json", experiment_record)
    artifacts.append(artifact_info(experiment_path, kind="experiment_record"))
    if clip_result:
        artifacts.extend(
            [
                artifact_info(clip_result["image_index_path"], kind="clip_image_index"),
                artifact_info(clip_result["text_index_path"], kind="clip_text_index"),
                artifact_info(clip_result["metadata_path"], kind="clip_index_metadata"),
            ]
        )
    manifest["artifacts"] = artifacts
    manifest_path = write_json(target_dir / "artifact_manifest.json", manifest)
    preflight = build_preflight_report(
        normalized_path=normalized,
        shots_path=shots_path,
        frames_dir=target_dir / "frames",
        index_path=index_path,
        audio_present=has_audio,
        asr_status=asr_status,
        visual_provider=describer.provider,
        shot_count=len(shots),
    )
    preflight_path = write_json(target_dir / "preflight_report.json", preflight)
    video.metadata.update(
        {
            "artifact_manifest_path": str(manifest_path),
            "experiment_record_path": str(experiment_path),
            "preflight_report_path": str(preflight_path),
            "preflight_valid": preflight["valid"],
            "preflight_issue_count": len(preflight["issues"]),
            "preflight_warning_count": len(preflight["warnings"]),
            "clip_status": clip_status,
            "clip_error": clip_error,
        }
    )
    return {
        "project_id": project.project_id,
        "video_id": video.video_id,
        "status": video.status.value,
        "duration_seconds": duration,
        "shot_count": len(shots),
        "has_audio": has_audio,
        "asr_status": video.metadata["asr_status"],
        "asr_error": asr_error,
        "subtitle_count": len(video.subtitles),
        "visual_provider": describer.provider,
        "video_type": type_result["label"],
        "video_type_confidence": type_result["confidence"],
        "clip_status": clip_status,
        "clip_error": clip_error,
        "run_id": run_id,
        "cache_key": cache_key,
        "artifact_manifest": str(manifest_path),
        "experiment_record": str(experiment_path),
        "preflight_report": str(preflight_path),
        "preflight_valid": preflight["valid"],
        "elapsed_seconds": video.metadata["elapsed_seconds"],
        "cache_hits": cache.hits,
    }
