import json
from pathlib import Path

from scripts.check_evaluation_lock import build_lock_report


def test_lock_preflight_reports_planning_manifest_gaps(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "data_role": "thesis_evaluation",
        "status": "planning",
        "videos": [{
            "video_id": "v1",
            "source_id": "source-1",
            "family_id": "family-1",
            "category": "oral",
            "split": "validation",
            "duration_seconds": 10,
            "source_sha256": "a" * 64,
            "local_path": "data/evaluation-local/v1.mp4",
            "shot_annotation_path": "annotations/shots/pending.jsonl",
            "subtitle_annotation_path": "annotations/subtitles/pending.jsonl",
            "retrieval_annotation_path": "annotations/retrieval/pending.jsonl",
            "edit_request_annotation_path": "annotations/edit_requests/pending.jsonl",
        }],
        "queries": [],
    }), encoding="utf-8")

    report = build_lock_report(manifest)

    assert report["ready_for_lock"] is False
    assert report["current_status"] == "planning"
    assert any("至少需要 100 段" in item for item in report["blockers"])
    assert any(item.startswith("标注：") for item in report["blockers"])
    assert any(item.startswith("媒体：") for item in report["blockers"])
