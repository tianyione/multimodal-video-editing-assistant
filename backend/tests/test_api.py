from fastapi.testclient import TestClient
import shutil
from pathlib import Path

from backend.app.main import app


client = TestClient(app)


def test_health_and_frontend_are_available():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["cloud_visual_configured"] is False
    page = client.get("/")
    assert page.status_code == 200
    assert "音视频剪辑智能助手" in page.text


def test_search_cache_status_is_observable():
    response = client.get("/search/cache")
    assert response.status_code == 200
    body = response.json()
    assert body["entries"] >= 0
    assert body["limit"] == 16
    assert body["hits"] >= 0


def test_validate_endpoint_returns_issue_details():
    response = client.post(
        "/scripts/validate",
        json={
            "script": {
                "task": "compose",
                "clips": [{"op": "SELECT", "start_seconds": 0, "end_seconds": 2}, {"op": "EXPORT", "format": "mp4"}],
            },
            "source_duration": 2,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert body["issues"]


def test_render_script_endpoint_executes_real_ffmpeg(tmp_path: Path):
    source = Path("data/baseline/results/oral_01/normalized.mp4")
    target = tmp_path / "rendered.mp4"
    response = client.post(
        "/scripts/render",
        json={
            "script": {
                "task": "api_render_smoke",
                "clips": [
                    {"op": "SELECT", "start_seconds": 0, "end_seconds": 1.0},
                    {"op": "TRIM", "start_seconds": 0, "end_seconds": 1.0},
                    {"op": "EXPORT", "format": "mp4"},
                ],
            },
            "source": str(source),
            "target": str(target),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["duration_seconds"] > 0
    assert Path(body["target"]).exists()


def test_project_upload_process_shots_and_search_round_trip():
    project_response = client.post("/projects", json={"name": "API 冒烟项目"})
    assert project_response.status_code == 200
    project_id = project_response.json()["project_id"]
    source = Path("data/baseline/raw/scenery_01.mp4")
    try:
        with source.open("rb") as stream:
            upload = client.post(
                f"/projects/{project_id}/videos",
                files={"file": ("scenery_01.mp4", stream, "video/mp4")},
            )
        assert upload.status_code == 200
        video_id = upload.json()["video"]["video_id"]
        processed = client.post(f"/projects/{project_id}/videos/{video_id}/process")
        assert processed.status_code == 200
        assert processed.json()["status"] == "success"
        assert processed.json()["run_id"]
        assert processed.json()["clip_status"] == "disabled"
        assert processed.json()["preflight_valid"] is True
        status = client.get(f"/projects/{project_id}/videos/{video_id}/status")
        assert status.status_code == 200
        assert status.json()["progress"] == 100
        assert status.json()["status"] == "success"
        artifacts = client.get(f"/projects/{project_id}/videos/{video_id}/artifacts")
        assert artifacts.status_code == 200
        assert artifacts.json()["manifest"]["run_id"] == processed.json()["run_id"]
        assert artifacts.json()["preflight"]["valid"] is True
        assert artifacts.json()["experiment"]["targets"]["status"] == "not_evaluated"
        artifact_kinds = {item["kind"] for item in artifacts.json()["manifest"]["artifacts"]}
        assert "experiment_record" in artifact_kinds
        shots = client.get(f"/projects/{project_id}/videos/{video_id}/shots")
        assert shots.status_code == 200
        assert shots.json()["shots"]
        search = client.post(f"/projects/{project_id}/search", json={"query": "绿色画面"})
        assert search.status_code == 200
        assert search.json()["strategy"] == "lexical_fallback"
        transcribe = client.post(f"/projects/{project_id}/videos/{video_id}/transcribe")
        assert transcribe.status_code == 200
        assert transcribe.json()["status"] == "skipped_no_audio"
        imported = client.post(
            f"/projects/{project_id}/videos/{video_id}/subtitles/import",
            json={"records": [{"start": 0, "end": 1, "text": "第一条字幕"}]},
        )
        assert imported.status_code == 200
        subtitle_id = imported.json()["subtitles"][0]["subtitle_id"]
        edited = client.put(
            f"/projects/{project_id}/videos/{video_id}/subtitles/{subtitle_id}",
            json={"text": "修改后的字幕"},
        )
        assert edited.status_code == 200
        assert edited.json()["subtitles"][0]["text"] == "修改后的字幕"
        exported = client.get(f"/projects/{project_id}/videos/{video_id}/subtitles/export?format=ass")
        assert exported.status_code == 200
        assert "[Events]" in exported.text
    finally:
        for path in [
            Path("data/projects") / f"{project_id}.json",
            Path("data/uploads") / project_id,
            Path("data/processed") / project_id,
        ]:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                path.unlink()
