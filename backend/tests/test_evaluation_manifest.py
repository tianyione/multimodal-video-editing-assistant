import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_evaluation_manifest import validate_manifest


def _video(video_id="v1", family_id="f1", split="dev", category="oral"):
    return {
        "video_id": video_id,
        "source_id": "source-1",
        "family_id": family_id,
        "category": category,
        "split": split,
        "duration_seconds": 10,
        "source_sha256": "a" * 64,
        "local_path": "data/evaluation-local/v1.mp4",
    }


def test_planning_manifest_allows_empty_video_list():
    errors = validate_manifest({"data_role": "thesis_evaluation", "status": "planning", "videos": [], "queries": []}, planning=True)
    assert errors == []


def test_family_cannot_cross_splits():
    payload = {
        "data_role": "thesis_evaluation",
        "status": "planning",
        "videos": [_video(), _video("v2", split="test")],
        "queries": [],
    }
    errors = validate_manifest(payload, planning=True)
    assert any("跨 split" in error for error in errors)


def test_source_id_and_hash_cannot_cross_splits():
    first = _video("v1", family_id="f1", split="dev")
    second = _video("v2", family_id="f2", split="test")
    second["source_id"] = first["source_id"]
    second["source_sha256"] = first["source_sha256"]
    payload = {"data_role": "thesis_evaluation", "status": "planning", "videos": [first, second], "queries": []}

    errors = validate_manifest(payload, planning=True)

    assert any("source_id" in error and "跨 split" in error for error in errors)
    assert any("source_sha256" in error and "跨 split" in error for error in errors)


def test_locked_manifest_rejects_incomplete_dataset():
    payload = {"data_role": "thesis_evaluation", "status": "locked", "videos": [], "queries": []}
    errors = validate_manifest(payload)
    assert any("至少需要 100 段" in error for error in errors)


def test_evaluation_manifest_rejects_generated_artifact_path():
    video = _video()
    video["local_path"] = "data/cache/derived.mp4"
    payload = {"data_role": "thesis_evaluation", "status": "planning", "videos": [video], "queries": []}
    errors = validate_manifest(payload, planning=True)
    assert any("缓存" in error for error in errors)


def test_evaluation_manifest_rejects_placeholder_hash():
    video = _video()
    video["source_sha256"] = "0" * 64
    payload = {"data_role": "thesis_evaluation", "status": "planning", "videos": [video], "queries": []}
    errors = validate_manifest(payload, planning=True)
    assert any("模板占位值" in error for error in errors)


def test_evaluation_manifest_rejects_blank_source_identity():
    video = _video()
    video["family_id"] = "  "
    payload = {"data_role": "thesis_evaluation", "status": "planning", "videos": [video], "queries": []}
    errors = validate_manifest(payload, planning=True)
    assert any("family_id 必须是非空字符串" in error for error in errors)


def test_locked_manifest_requires_annotation_paths():
    video = _video()
    payload = {
        "data_role": "thesis_evaluation", "status": "locked",
        "videos": [video] * 100, "queries": [],
    }
    payload["videos"] = [dict(video, video_id=f"v{i}", family_id=f"f{i}", category=("oral" if i < 50 else "interview" if i < 80 else "scenery"), split=("dev" if i < 60 else "validation" if i < 80 else "test")) for i in range(100)]
    errors = validate_manifest(payload)
    assert any("shot_annotation_path" in error for error in errors)

