"""检查 ASR 分块接缝人工复听报告的完成度。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

REQUIRED_FIELDS = (
    "reference_transcript",
    "duplicate_text",
    "omission_text",
    "timing_offset_seconds",
    "preferred_block_size_seconds",
    "reviewer_id",
    "notes",
)
COMPLETED_STATUSES = {"reviewed", "completed", "adjudicated"}


def build_progress(report_path: Path) -> dict:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    items = payload.get("review_items", [])
    statuses = Counter()
    pending_items = []
    completed_items = []
    for index, item in enumerate(items, 1):
        review = item.get("human_review") or {}
        status = str(review.get("status") or "pending")
        statuses[status] += 1
        missing = [field for field in REQUIRED_FIELDS if review.get(field) in (None, "")]
        complete = status in COMPLETED_STATUSES and not missing
        row = {
            "index": index,
            "boundary_seconds": item.get("boundary_seconds"),
            "status": status,
            "missing_fields": missing,
            "complete": complete,
        }
        (completed_items if complete else pending_items).append(row)
    return {
        "schema_version": "asr-boundary-review-progress-0.1",
        "report": str(report_path),
        "source_sha256": payload.get("source_sha256"),
        "total_items": len(items),
        "completed_items": len(completed_items),
        "pending_items": len(pending_items),
        "status_counts": dict(sorted(statuses.items())),
        "review_complete": bool(items) and not pending_items,
        "pending": pending_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-complete", action="store_true", help="待复听项存在时返回失败")
    args = parser.parse_args()
    try:
        progress = build_progress(args.report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"❌ ASR 接缝进度检查失败：{exc}", file=sys.stderr)
        return 2
    print(
        f"✅ ASR 接缝进度：共 {progress['total_items']} 项，"
        f"已完成 {progress['completed_items']} 项，待复听 {progress['pending_items']} 项"
    )
    if args.output:
        print(f"报告：{args.output}")
    if args.require_complete and not progress["review_complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
