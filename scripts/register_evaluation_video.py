"""把一段本地真实视频登记到论文评测清单。

该脚本只写入脱敏元数据，不复制媒体文件。它会计算 SHA-256、调用 ffprobe
读取媒体属性，并在原子替换清单前复用验证集结构检查，避免半写入或漏填记录。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.artifact_contracts import sha256_file
from backend.app.services.media_tools import probe_media
from scripts.validate_evaluation_manifest import validate_manifest

ALLOWED_CATEGORIES = {"oral", "interview", "scenery"}
ALLOWED_SPLITS = {"dev", "validation", "test"}
ALLOWED_SUFFIXES = {".mp4", ".mkv", ".mov"}

def _first_stream(payload: dict, codec_type: str) -> dict:
    return next((item for item in payload.get("streams", []) if item.get("codec_type") == codec_type), {})

def _fps(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        numerator, denominator = value.split("/", 1)
        denominator_value = float(denominator)
        return round(float(numerator) / denominator_value, 6) if denominator_value else None
    except (ValueError, ZeroDivisionError):
        return None

def build_video_record(*, video_id: str, source_id: str, family_id: str, category: str, split: str, path: Path, license_name: str, license_url: str, provenance: str, language: str, noise_level: str, speaker_count: int | None, shot_annotation_path: str, subtitle_annotation_path: str, retrieval_annotation_path: str, edit_request_annotation_path: str, retrieved_at: str, probe: dict) -> dict:
    if category not in ALLOWED_CATEGORIES or split not in ALLOWED_SPLITS:
        raise ValueError("category 或 split 不在允许集合中")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError("仅支持 MP4、MKV 和 MOV")
    video_stream = _first_stream(probe, "video")
    if not video_stream:
        raise ValueError("文件中没有视频流")
    duration = float((probe.get("format") or {}).get("duration") or 0)
    if duration <= 0:
        raise ValueError("媒体时长必须大于 0")
    try:
        display_path = path.relative_to(ROOT).as_posix()
    except ValueError:
        display_path = str(path)
    return {
        "video_id": video_id, "source_id": source_id, "family_id": family_id,
        "category": category, "split": split, "title": path.stem,
        "license": license_name, "license_url": license_url, "provenance": provenance,
        "retrieved_at": retrieved_at, "local_path": display_path,
        "source_sha256": sha256_file(path), "duration_seconds": round(duration, 6),
        "format": path.suffix.lower()[1:], "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0), "fps": _fps(video_stream.get("r_frame_rate")),
        "language": language, "has_audio": bool(_first_stream(probe, "audio")),
        "noise_level": noise_level, "speaker_count": speaker_count,
        "shot_annotation_path": shot_annotation_path, "subtitle_annotation_path": subtitle_annotation_path,
        "retrieval_annotation_path": retrieval_annotation_path, "edit_request_annotation_path": edit_request_annotation_path,
        "notes": "由 register_evaluation_video.py 登记，仍需人工核对来源许可与标注内容",
    }

def register_video(manifest_path: Path, record: dict) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = payload.setdefault("videos", [])
    if any(item.get("video_id") == record["video_id"] for item in videos):
        raise ValueError(f"video_id 已存在：{record['video_id']}")
    if any(item.get("family_id") == record["family_id"] and item.get("split") != record["split"] for item in videos):
        raise ValueError(f"family_id 已在其他 split：{record['family_id']}")
    videos.append(record)
    errors = validate_manifest(payload, planning=payload.get("status") == "planning")
    if errors:
        raise ValueError("登记后清单未通过检查：" + "；".join(errors))
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/evaluation/manifest.json"))
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--video-id", required=True); parser.add_argument("--source-id", required=True); parser.add_argument("--family-id", required=True)
    parser.add_argument("--category", choices=sorted(ALLOWED_CATEGORIES), required=True); parser.add_argument("--split", choices=sorted(ALLOWED_SPLITS), required=True)
    parser.add_argument("--license", dest="license_name", required=True); parser.add_argument("--provenance", required=True)
    parser.add_argument("--license-url", default="")
    parser.add_argument("--language", default="zh"); parser.add_argument("--noise-level", default="unknown"); parser.add_argument("--speaker-count", type=int)
    parser.add_argument("--shot-annotation-path", default=""); parser.add_argument("--subtitle-annotation-path", default=""); parser.add_argument("--retrieval-annotation-path", default=""); parser.add_argument("--edit-request-annotation-path", default="")
    parser.add_argument("--retrieved-at", default=date.today().isoformat())
    args = parser.parse_args(); path = args.path.resolve()
    if not path.is_file():
        print(f"❌ 文件不存在：{path}", file=sys.stderr); return 2
    try:
        record = build_video_record(video_id=args.video_id, source_id=args.source_id, family_id=args.family_id, category=args.category, split=args.split, path=path, license_name=args.license_name, license_url=args.license_url, provenance=args.provenance, language=args.language, noise_level=args.noise_level, speaker_count=args.speaker_count, shot_annotation_path=args.shot_annotation_path, subtitle_annotation_path=args.subtitle_annotation_path, retrieval_annotation_path=args.retrieval_annotation_path, edit_request_annotation_path=args.edit_request_annotation_path, retrieved_at=args.retrieved_at, probe=probe_media(path))
        register_video(args.manifest, record)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"❌ 登记失败：{exc}", file=sys.stderr); return 1
    print(f"✅ 已登记 {record['video_id']}，SHA-256={record['source_sha256']}"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
