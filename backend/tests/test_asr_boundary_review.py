import json
from pathlib import Path

from scripts.check_asr_boundary_review import build_progress


def test_boundary_review_progress_requires_human_fields(tmp_path: Path):
    report = tmp_path / "review.json"
    report.write_text(json.dumps({
        "source_sha256": "a" * 64,
        "review_items": [
            {"boundary_seconds": 60, "human_review": {"status": "pending"}},
            {"boundary_seconds": 120, "human_review": {
                "status": "reviewed",
                "reference_transcript": "原音文本",
                "duplicate_text": "无",
                "omission_text": "无",
                "timing_offset_seconds": 0.1,
                "preferred_block_size_seconds": 120,
                "reviewer_id": "reviewer-1",
                "notes": "已复听",
            }},
        ],
    }), encoding="utf-8")

    progress = build_progress(report)

    assert progress["total_items"] == 2
    assert progress["completed_items"] == 1
    assert progress["pending_items"] == 1
    assert progress["review_complete"] is False
