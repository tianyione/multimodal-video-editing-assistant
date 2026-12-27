from pathlib import Path
import json

from scripts.register_evaluation_video import build_video_record, register_video
from backend.app.services.artifact_contracts import sha256_file


def test_build_video_record_reads_probe_and_hash(tmp_path):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"sample-media")
    record = build_video_record(
        video_id="oral_001", source_id="src_001", family_id="family_001",
        category="oral", split="dev", path=media, license_name="self-recorded",
        license_url="",
        provenance="local capture", language="zh", noise_level="low", speaker_count=1,
        shot_annotation_path="annotations/shots/oral_001.jsonl",
        subtitle_annotation_path="annotations/subtitles/oral_001.jsonl",
        retrieval_annotation_path="annotations/retrieval/oral_001.jsonl",
        edit_request_annotation_path="annotations/edit_requests/oral_001.jsonl",
        retrieved_at="2026-12-26",
        probe={"format": {"duration": "12.5"}, "streams": [
            {"codec_type": "video", "width": 1280, "height": 720, "r_frame_rate": "25/1"},
            {"codec_type": "audio"},
        ]},
    )
    assert record["source_sha256"] == sha256_file(media)
    assert record["duration_seconds"] == 12.5
    assert record["fps"] == 25.0
    assert record["has_audio"] is True
    assert record["local_path"].endswith("sample.mp4")


def test_register_video_writes_atomically_and_rejects_cross_split(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "data_role": "thesis_evaluation", "status": "planning", "videos": [], "queries": []
    }), encoding="utf-8")
    record = {
        "video_id": "oral_001", "source_id": "src_001", "family_id": "family_001",
        "category": "oral", "split": "dev", "duration_seconds": 1,
        "source_sha256": "a" * 64, "local_path": "D:/evaluation/oral_001.mp4",
    }
    register_video(manifest, record)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["videos"][0]["video_id"] == "oral_001"
    other = dict(record, video_id="oral_002", split="test")
    try:
        register_video(manifest, other)
    except ValueError as exc:
        assert "其他 split" in str(exc)
    else:
        raise AssertionError("跨 split family_id 应被拒绝")
