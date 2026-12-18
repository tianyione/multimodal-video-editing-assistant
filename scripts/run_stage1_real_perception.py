"""阶段一。处理 6 段真实画面样本并记录字幕链路状态。

6 段样本用于真实画面、镜头切分、代表帧和工程索引验证。当前样本均无音频，
因此视频级 ASR 会显式跳过。隔离环境 ASR 另对已有语音 WAV 做一次验证，
结果和视频感知结果分开记录。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.artifact_contracts import installed_version, sha256_file
from backend.app.services.index_pipeline import build_faiss_index
from backend.app.services.isolated_asr import run_isolated_asr
from backend.app.services.media_tools import probe_media
from backend.app.services.shot_pipeline import (
    build_shots,
    detect_pyscenedetect,
    detect_transnet,
    extract_representative_frames,
    merge_boundaries,
    normalize_video,
    save_shots,
)
from backend.app.services.visual_describer import build_visual_describer


MANIFEST = ROOT / "data" / "real_samples" / "stage1_manifest.json"
OUTPUT_ROOT = ROOT / "data" / "real_samples" / "stage1_results"


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def process_item(item: dict, describer) -> dict:
    started = time.perf_counter()
    source = ROOT / item["source_path"]
    target = OUTPUT_ROOT / item["id"]
    target.mkdir(parents=True, exist_ok=True)
    normalized = target / "normalized.mp4"
    normalize_video(source, normalized)
    metadata = probe_media(normalized)
    video_stream = next(stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "video")
    fps_num, fps_den = (int(part) for part in video_stream.get("r_frame_rate", "25/1").split("/"))
    fps = fps_num / fps_den if fps_den else 25.0
    duration = float(metadata.get("format", {}).get("duration", 0.0))
    total_frames = max(1, int(round(duration * fps)))
    transnet = detect_transnet(normalized)
    pyscene = detect_pyscenedetect(normalized)
    boundaries = merge_boundaries(transnet, pyscene)
    shots = build_shots(boundaries, total_frames, fps)
    extract_representative_frames(normalized, shots, target / "frames")
    frame_shots = [shot for shot in shots if shot.representative_frame]
    descriptions = describer.describe([shot.representative_frame for shot in frame_shots])
    for shot, description in zip(frame_shots, descriptions):
        shot.description = description.text
        shot.metadata["visual_provider"] = description.provider
        shot.metadata["visual_confidence"] = description.confidence
    shots_path = save_shots(shots, target / "shots.json")
    frame_paths = [shot.representative_frame for shot in frame_shots]
    index_path = build_faiss_index(frame_paths, target / "frames.faiss") if frame_paths else None
    has_audio = any(stream.get("codec_type") == "audio" for stream in metadata.get("streams", []))
    asr_status = "skipped_no_audio"
    asr_error = None
    transcript_path = None
    if has_audio:
        asr_dir = target / "asr"
        try:
            run_isolated_asr(normalized, asr_dir, model=item.get("asr_model", "tiny"), language=item.get("language"))
            asr_status = "success_isolated_environment"
            transcript_path = asr_dir / "transcript.json"
        except Exception as exc:
            asr_status = "failed_isolated_environment"
            asr_error = str(exc)
    report = {
        "id": item["id"],
        "category": item["category"],
        "source_path": relative(source),
        "source_sha256": sha256_file(source),
        "source_type": item.get("source_type", "real_development_sample"),
        "duration_seconds": round(duration, 3),
        "resolution": f"{video_stream.get('width')}x{video_stream.get('height')}",
        "fps": round(fps, 3),
        "has_audio": has_audio,
        "transnet_count": len(transnet),
        "pyscenedetect_count": len(pyscene),
        "merged_boundary_count": len(boundaries),
        "shot_count": len(shots),
        "representative_frame_count": len(frame_paths),
        "visual_provider": describer.provider,
        "index_provider": "color_histogram_engine_smoke",
        "asr_status": asr_status,
        "asr_error": asr_error,
        "artifacts": {
            "normalized": relative(normalized),
            "shots": relative(shots_path),
            "frames": relative(target / "frames"),
            "index": relative(index_path) if index_path else None,
            "transcript": relative(transcript_path) if transcript_path else None,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "data_role": "engineering_real_sample_stage1",
        "target_evaluation_status": "not_evaluated",
    }
    (target / "perception_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def validate_isolated_asr() -> dict:
    source = ROOT / "data" / "baseline" / "raw" / "speech_en.wav"
    output = OUTPUT_ROOT / "asr_validation"
    try:
        records = run_isolated_asr(source, output, model="tiny", language="en")
        return {
            "source_path": relative(source),
            "status": "success_isolated_environment",
            "segments": len(records),
            "transcript": relative(output / "transcript.json"),
            "subtitle": relative(output / "subtitle.srt"),
            "data_role": "engineering_asr_validation",
            "target_evaluation_status": "not_evaluated",
        }
    except Exception as exc:
        return {
            "source_path": relative(source),
            "status": "failed_isolated_environment",
            "error": str(exc),
            "data_role": "engineering_asr_validation",
            "target_evaluation_status": "not_evaluated",
        }


def process_audio_item(item: dict) -> dict:
    started = time.perf_counter()
    source = ROOT / item["source_path"]
    target = OUTPUT_ROOT / "audio_samples" / item["id"]
    target.mkdir(parents=True, exist_ok=True)
    normalized = target / "normalized.mp4"
    normalize_video(source, normalized)
    metadata = probe_media(normalized)
    audio_stream = next((stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "audio"), None)
    report = {
        "id": item["id"],
        "category": item["category"],
        "source_path": relative(source),
        "source_sha256": sha256_file(source),
        "source_type": item["source_type"],
        "source_page": item["page_url"],
        "license": item["license_url"],
        "duration_seconds": round(float(metadata.get("format", {}).get("duration", 0.0)), 3),
        "has_audio": audio_stream is not None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "audio_sample_rate": audio_stream.get("sample_rate") if audio_stream else None,
        "audio_channels": audio_stream.get("channels") if audio_stream else None,
        "data_role": "engineering_audio_sample_stage1",
        "target_evaluation_status": "not_evaluated",
        "artifacts": {"normalized": relative(normalized)},
    }
    if audio_stream is None:
        report.update({"asr_status": "skipped_no_audio", "segments": 0})
    else:
        try:
            records = run_isolated_asr(normalized, target / "asr", model="tiny", language=item.get("language"))
            report.update(
                {
                    "asr_status": "success_isolated_environment",
                    "segments": len(records),
                    "artifacts": {
                        "normalized": relative(normalized),
                        "transcript": relative(target / "asr" / "transcript.json"),
                        "subtitle": relative(target / "asr" / "subtitle.srt"),
                    },
                }
            )
        except Exception as exc:
            report.update({"asr_status": "failed_isolated_environment", "segments": 0, "asr_error": str(exc)})
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    (target / "audio_perception_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    describer = build_visual_describer()
    reports = [process_item(item, describer) for item in manifest["items"]]
    audio_reports = [process_audio_item(item) for item in manifest.get("audio_items", [])]
    asr_validation = validate_isolated_asr()
    summary = {
        "schema_version": "stage1-0.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sample_count": len(reports),
        "sample_ids": [report["id"] for report in reports],
        "audio_sample_count": sum(report["has_audio"] for report in reports),
        "asr_status_counts": {status: sum(report["asr_status"] == status for report in reports) for status in sorted({report["asr_status"] for report in reports})},
        "total_shot_count": sum(report["shot_count"] for report in reports),
        "total_elapsed_seconds": round(sum(report["elapsed_seconds"] for report in reports), 3),
        "visual_provider": describer.provider,
        "asr_validation": asr_validation,
        "audio_sample_reports": audio_reports,
        "targets": {
            "status": "not_evaluated",
            "message": "6 段样本用于工程真实画面验证。由于视频均无音频，未填写视频字幕质量指标。",
        },
        "reports": reports,
        "runtime": {
            "transnetv2_pytorch": installed_version("transnetv2-pytorch"),
            "scenedetect": installed_version("scenedetect"),
            "faster_whisper": installed_version("faster-whisper"),
        },
    }
    report_path = OUTPUT_ROOT / "stage1_real_perception_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)
    print(json.dumps({"sample_count": len(reports), "total_shot_count": summary["total_shot_count"], "asr_validation": asr_validation}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
