"""汇总独立验证集三层人工标注进度。

该脚本只读取 manifest 和标注文件，不把 pending 占位文件视为真值。
输出报告用于人工安排标注和锁定前检查，不能替代严格校验器。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.validate_evaluation_annotations import _load_records
except ModuleNotFoundError:
    from validate_evaluation_annotations import _load_records


KINDS = ("shot", "subtitle", "retrieval", "edit_request")
PATH_FIELDS = {
    "shot": "shot_annotation_path",
    "subtitle": "subtitle_annotation_path",
    "retrieval": "retrieval_annotation_path",
    "edit_request": "edit_request_annotation_path",
}


def summarize_file(root: Path, video: dict, kind: str) -> dict:
    value = video.get(PATH_FIELDS[kind])
    if not isinstance(value, str) or not value.strip():
        return {"status": "missing_path", "records": 0, "review_status": {}}
    path = (root / value).resolve()
    if not path.is_file():
        status = "pending" if "pending" in path.name else "missing"
        return {"status": status, "path": value, "records": 0, "review_status": {}}
    records, errors = _load_records(path)
    video_id = str(video.get("video_id", ""))
    matched = [record for record in records if record.get("video_id") == video_id]
    statuses = Counter(str(record.get("review_status", "unknown")) for record in matched)
    return {
        "status": "complete" if matched and not errors else "invalid" if errors else "empty",
        "path": value,
        "records": len(matched),
        "file_records": len(records),
        "review_status": dict(sorted(statuses.items())),
        "errors": errors[:5],
    }


def build_report(manifest_path: Path) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = []
    category_counts = Counter()
    split_counts = Counter()
    complete_count = 0
    for video in payload.get("videos", []):
        category = str(video.get("category", "unknown"))
        split = str(video.get("split", "unknown"))
        category_counts[category] += 1
        split_counts[split] += 1
        annotations = {kind: summarize_file(ROOT, video, kind) for kind in KINDS}
        complete = all(item["status"] == "complete" for item in annotations.values())
        if complete:
            complete_count += 1
        videos.append({
            "video_id": video.get("video_id"),
            "category": category,
            "split": split,
            "duration_seconds": video.get("duration_seconds"),
            "annotation_complete": complete,
            "annotations": annotations,
        })
    return {
        "schema_version": "evaluation-annotation-progress-0.1",
        "generated_at": date.today().isoformat(),
        "manifest": str(manifest_path),
        "dataset_status": payload.get("status"),
        "video_count": len(videos),
        "annotation_complete_video_count": complete_count,
        "annotation_pending_video_count": len(videos) - complete_count,
        "category_counts": dict(sorted(category_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "videos": videos,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/cache/evaluation_annotation_progress_20261226.json"))
    args = parser.parse_args()
    try:
        report = build_report(args.manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"❌ 标注进度报告失败：{exc}", file=sys.stderr)
        return 1
    print(
        f"✅ 标注进度报告已生成，视频 {report['video_count']} 段，"
        f"完整 {report['annotation_complete_video_count']} 段，"
        f"待标注 {report['annotation_pending_video_count']} 段：{args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
