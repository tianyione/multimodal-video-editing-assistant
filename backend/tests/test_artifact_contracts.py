import json

from backend.app.services.artifact_contracts import (
    ARTIFACT_SCHEMA_VERSION,
    build_cache_key,
    build_preflight_report,
    sha256_file,
    write_json,
)


def test_cache_key_is_stable_and_changes_with_source(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"video-content")
    first = build_cache_key(source_hash=sha256_file(source), stage="perception", parameters={"frames": 3}, model_version="m1")
    second = build_cache_key(source_hash=sha256_file(source), stage="perception", parameters={"frames": 3}, model_version="m1")
    changed = build_cache_key(source_hash="different", stage="perception", parameters={"frames": 3}, model_version="m1")
    assert first == second
    assert first != changed


def test_preflight_separates_blocking_issues_from_degradable_warnings(tmp_path):
    normalized = tmp_path / "normalized.mp4"
    shots = tmp_path / "shots.json"
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "shot_0001.jpg").write_bytes(b"frame")
    normalized.write_bytes(b"video")
    shots.write_text("[]", encoding="utf-8")
    report = build_preflight_report(
        normalized_path=normalized,
        shots_path=shots,
        frames_dir=frames,
        index_path=None,
        audio_present=True,
        asr_status="pending_isolated_environment",
        visual_provider="local_rule_fallback",
        shot_count=1,
    )
    assert report["schema_version"] == ARTIFACT_SCHEMA_VERSION
    assert report["valid"] is True
    warning_codes = {item["code"] for item in report["warnings"]}
    assert {"missing_vector_index", "asr_pending", "visual_fallback"} <= warning_codes
    assert report["issues"] == []


def test_write_json_creates_machine_readable_artifact(tmp_path):
    target = tmp_path / "nested" / "artifact.json"
    write_json(target, {"schema_version": ARTIFACT_SCHEMA_VERSION, "value": 1})
    assert json.loads(target.read_text(encoding="utf-8"))["value"] == 1
