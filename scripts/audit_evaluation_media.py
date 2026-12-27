"""审计论文评测清单与本地媒体文件的一致性。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from backend.app.services.artifact_contracts import sha256_file
from backend.app.services.media_tools import probe_media


def _stream(payload: dict, kind: str) -> dict:
    return next((item for item in payload.get("streams", []) if item.get("codec_type") == kind), {})


def _fps(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        numerator, denominator = value.split("/", 1)
        denominator_value = float(denominator)
        return float(numerator) / denominator_value if denominator_value else None
    except (ValueError, ZeroDivisionError):
        return None


def audit_manifest(manifest_path: Path, *, allow_missing: bool = False) -> list[dict]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: list[dict] = []
    for video in payload.get("videos", []):
        video_id = str(video.get("video_id", ""))
        raw_path = Path(str(video.get("local_path", "")))
        path = raw_path if raw_path.is_absolute() else (ROOT / raw_path)
        row = {"video_id": video_id, "path": str(path), "status": "ok", "checks": []}
        if not path.is_file():
            row["status"] = "missing" if allow_missing else "error"
            row["error"] = "本地媒体不存在"
            results.append(row)
            continue
        actual_hash = sha256_file(path)
        row["checks"].append("sha256")
        if actual_hash != video.get("source_sha256"):
            row["status"] = "error"
            row["error"] = "SHA-256 与登记清单不一致"
            row["actual_sha256"] = actual_hash
            results.append(row)
            continue
        metadata = probe_media(path)
        actual_duration = float((metadata.get("format") or {}).get("duration") or 0)
        expected_duration = float(video.get("duration_seconds") or 0)
        if abs(actual_duration - expected_duration) > 0.1:
            row["status"] = "error"
            row["error"] = f"时长不一致，登记 {expected_duration:.3f}，实际 {actual_duration:.3f}"
        video_stream = _stream(metadata, "video")
        for field in ("width", "height"):
            expected = video.get(field)
            actual = int(video_stream.get(field) or 0)
            if expected is not None and int(expected) != actual:
                row["status"] = "error"
                row["error"] = f"{field} 不一致，登记 {expected}，实际 {actual}"
        expected_fps = video.get("fps")
        actual_fps = _fps(video_stream.get("r_frame_rate"))
        if expected_fps is not None and actual_fps is not None and abs(float(expected_fps) - actual_fps) > 0.02:
            row["status"] = "error"
            row["error"] = f"fps 不一致，登记 {expected_fps}，实际 {actual_fps:.6f}"
        expected_audio = bool(video.get("has_audio"))
        if expected_audio != bool(_stream(metadata, "audio")):
            row["status"] = "error"
            row["error"] = "音轨存在性与登记清单不一致"
        row["checks"].extend(["duration", "resolution", "fps", "audio"])
        row["actual"] = {
            "duration_seconds": round(actual_duration, 6),
            "width": int(video_stream.get("width") or 0),
            "height": int(video_stream.get("height") or 0),
            "fps": round(actual_fps, 6) if actual_fps is not None else None,
            "has_audio": bool(_stream(metadata, "audio")),
        }
        results.append(row)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--allow-missing", action="store_true", help="规划阶段允许本地媒体尚未下载")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        rows = audit_manifest(args.manifest, allow_missing=args.allow_missing)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"❌ 媒体清单审计失败：{exc}", file=sys.stderr)
        return 2
    errors = [row for row in rows if row["status"] == "error"]
    missing = [row for row in rows if row["status"] == "missing"]
    report = {"report_role": "evaluation_media_manifest_audit", "rows": rows,
              "error_count": len(errors), "missing_count": len(missing)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if errors:
        print("❌ 论文评测媒体审计失败")
        for row in errors:
            print(f"- {row['video_id']}：{row.get('error')}")
        return 1
    print(f"✅ 论文评测媒体审计通过，{len(rows)} 段，缺失 {len(missing)} 段")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
