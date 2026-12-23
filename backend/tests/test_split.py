import time
from threading import Event
from fastapi.testclient import TestClient

from backend.app import main, config
from backend.app.domain.models import Project, Video, Subtitle
from backend.app.services import demand_analysis
from backend.app.storage.project_store import ProjectStore


def test_background_preserves_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    store = ProjectStore(tmp_path / "projects")
    v = Video("src", "in.mp4", 30, metadata={"upload_status":"validated", "has_audio":True})
    store.save(Project("demo", "demo", [v]))
    started, release = Event(), Event()

    def compute(video, directory):
        started.set()
        assert release.wait(6)
        video.subtitles = [Subtitle("raw", "原始内容", 0, 1)]
        return {}

    monkeypatch.setattr(demand_analysis, "speech_only", compute)
    with TestClient(main.create_app()) as c:
        base = "/projects/demo"
        url = base + "/videos/src"
        task = c.post(url+"/process/async?mode=speech").json()
        assert started.wait(2)
        try:
            result = c.post(url+"/subtitles/import", json={"records":[dict(start=1,end=3,text="用户校订")]})
            assert result.status_code == 200
            plan = c.post(base+"/plan", json={"instruction":"用户校订的对白，加字幕"}).json()["metadata"]["plan"]
            assert c.post(base+"/timeline",json=plan).status_code == 200
        finally:
            release.set()
        for _ in range(100):
            status = c.get("/tasks/"+task["task_id"]).json()["status"]
            if status == "success":
                break
            time.sleep(.02)
        assert status == "success"
        p = store.load("demo")
        assert p.videos[0].subtitles[0].text == "用户校订"
        assert len(p.edit_scripts) == 1
        assert not p.videos[0].shots
