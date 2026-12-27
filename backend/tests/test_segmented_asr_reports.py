import json
from pathlib import Path

from scripts import compare_segmented_asr_reports as compare


def write_report(path: Path, source_sha256=None):
    path.mkdir()
    payload = {
        "block_size_seconds": 120,
        "duration_seconds": 10,
        "elapsed_seconds": 1,
        "peak_process_tree_rss_mib": 2,
        "published_blocks": [{"end": 10, "cue_count": 1}],
        "failure": [],
    }
    if source_sha256 is not None:
        payload["source_sha256"] = source_sha256
    (path / "acceptance_report.json").write_text(json.dumps(payload), encoding="utf-8")
    (path / "block.json").write_text(json.dumps({"records": [{"text": "测试"}]}), encoding="utf-8")


def test_compare_rejects_mixed_hash_presence(tmp_path, monkeypatch, capsys):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_report(first, "a" * 64)
    write_report(second)
    monkeypatch.setattr("sys.argv", ["compare", str(first), str(second)])
    assert compare.main() == 1
    assert "字段不完整" in capsys.readouterr().err


def test_compare_accepts_all_legacy_reports_without_hash(tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_report(first)
    write_report(second)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr("sys.argv", ["compare", str(first), str(second), "--output", str(output)])
    assert compare.main() == 0
    assert json.loads(output.read_text(encoding="utf-8"))["source_sha256"] is None
