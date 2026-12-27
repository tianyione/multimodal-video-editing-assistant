import json
from pathlib import Path

from scripts.evaluate_asr_boundary_consistency import build_report


def _write_run(root: Path, size: int):
    directory = root / str(size)
    directory.mkdir()
    (directory / "acceptance_report.json").write_text(json.dumps({
        "block_size_seconds": size,
        "duration_seconds": 90,
        "source_sha256": "a" * 64,
        "published_blocks": [{"start": 0, "end": 30}, {"start": 30, "end": 90}],
    }), encoding="utf-8")
    (directory / "0-30-32.json").write_text(json.dumps({"records": [{"start": 10, "end": 12, "text": "第一句"}]}), encoding="utf-8")
    (directory / "30-90-92.json").write_text(json.dumps({"records": [{"start": 2, "end": 4, "text": "第二句"}]}), encoding="utf-8")
    return directory


def test_boundary_report_aligns_runs_and_requires_human_review(tmp_path: Path):
    report = build_report([_write_run(tmp_path, 60), _write_run(tmp_path, 120)])

    assert report["source_sha256"] == "a" * 64
    assert report["review_items"][0]["human_review"]["status"] == "pending"
    assert report["review_items"][0]["runs"]["60"]
    assert report["runs"]["60"]["structural"]["overlap_count_within_block"] == 0
