import json
from pathlib import Path

from scripts.report_evaluation_annotation_progress import build_report


def test_annotation_progress_keeps_pending_placeholders_out_of_truth(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "status": "planning",
        "videos": [{
            "video_id": "v1",
            "category": "oral",
            "split": "validation",
            "duration_seconds": 10,
            "shot_annotation_path": "annotations/shots/independent_pending.jsonl",
            "subtitle_annotation_path": "annotations/subtitles/independent_pending.jsonl",
            "retrieval_annotation_path": "annotations/retrieval/independent_pending.jsonl",
            "edit_request_annotation_path": "annotations/edit_requests/independent_pending.jsonl",
        }],
    }), encoding="utf-8")

    report = build_report(manifest)

    assert report["video_count"] == 1
    assert report["annotation_complete_video_count"] == 0
    assert report["annotation_pending_video_count"] == 1
    assert all(item["status"] == "pending" for item in report["videos"][0]["annotations"].values())
