import json
from pathlib import Path

from scripts import audit_evaluation_media as audit


def test_audit_evaluation_media_checks_registered_attributes(tmp_path, monkeypatch):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"sample")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "sha256_file", lambda path: "a" * 64)
    monkeypatch.setattr(audit, "probe_media", lambda path: {
        "format": {"duration": "10.0"},
        "streams": [
            {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "25/1"},
            {"codec_type": "audio"},
        ],
    })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"videos": [{
        "video_id": "v1", "local_path": "sample.mp4", "source_sha256": "a" * 64,
        "duration_seconds": 10, "width": 1920, "height": 1080, "fps": 25, "has_audio": True,
    }]}), encoding="utf-8")

    rows = audit.audit_manifest(manifest)

    assert rows[0]["status"] == "ok"
    assert rows[0]["actual"]["fps"] == 25.0


def test_audit_evaluation_media_rejects_hash_mismatch(tmp_path, monkeypatch):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"sample")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "sha256_file", lambda path: "b" * 64)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"videos": [{
        "video_id": "v1", "local_path": "sample.mp4", "source_sha256": "a" * 64,
        "duration_seconds": 10,
    }]}), encoding="utf-8")

    rows = audit.audit_manifest(manifest)

    assert rows[0]["status"] == "error"
    assert "SHA-256" in rows[0]["error"]
