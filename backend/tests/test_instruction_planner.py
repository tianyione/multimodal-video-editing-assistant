import json

import pytest
from fastapi.testclient import TestClient

from backend.app import config, main
from backend.app.domain.models import Project, Shot, TaskStatus, Video
from backend.app.storage.project_store import ProjectStore


class SimulatedProvider:
    model = "test-double"
    version = "test-1"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def complete(self, *, messages, schema):
        self.calls.append((messages, schema))
        return next(self.replies)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    store = ProjectStore(tmp_path / "projects")
    project = Project("test", "测试", [
        Video("v1", "private.mp4", duration_seconds=10, status=TaskStatus.SUCCESS, shots=[
            Shot("s1", 0, 4, description="海面", transcript="私密字幕"),
            Shot("s2", 4, 10, description="山林"),
        ])
    ])
    store.save(project)
    return store


def draft():
    return {"task": "compose", "target_duration_seconds": 4, "clips": [
        {"op": "SELECT", "shot": 2, "label": "山林"},
        {"op": "TRIM", "start_seconds": 5, "end_seconds": 9},
        {"op": "EXPORT", "format": "mp4", "resolution": "720p", "mute": False}
    ]}


BASE = "/projects/test"


def test_assisted_request_snapshot_replay_and_version(studio):
    with TestClient(main.create_app()) as client:
        old = client.post(BASE + "/plan", json={"instruction": "第一个镜头"}).json()
        body = {"instruction": "换成山林，保持原时长", "current": old["metadata"]["plan"]}
        record = client.post(BASE + "/requests", json=body).json()
        path = BASE + "/requests/" + record["id"]
        assert client.get(path).json()["context"]["current"]["segments"][0]["shot"] == 1
        assert client.get(path.replace("/test/", "/other/")).status_code == 404
        response = client.post(path + "/reply", json=draft())
        assert response.status_code == 200
        assert client.post(path + "/reply", json=draft()).status_code == 409
        assert studio.load("test").edit_scripts == []
        script = client.get(path).json()["script"]
        plan = script["metadata"]["plan"]
        assert plan["segments"][0]["shot_id"] == "s2"
        assert script["metadata"]["parser"] == "chat_assisted"
        plan["resolution"] = "1080p"
        saved = client.post(BASE + "/timeline", json=plan).json()
        assert saved["metadata"]["edited"] is True
        assert saved["metadata"]["parser"] == "chat_assisted"
        assert len(studio.load("test").edit_scripts) == 1


@pytest.mark.parametrize("change", ["unknown", "overrun", "command", "order", "target", "invalid_type"])
def test_rejected_reply_leaves_request_pending(studio, change):
    with TestClient(main.create_app()) as client:
        ident = client.post(BASE + "/requests", json={"instruction": "选山林"}).json()["id"]
        path = BASE + "/requests/" + ident
        data = draft()
        if change == "unknown":
            data["clips"][0]["shot"] = 3
        elif change == "overrun":
            data["clips"][1].update(start_seconds=3, end_seconds=7)
        elif change == "command":
            data["clips"][-1]["command"] = "ffmpeg"
        elif change == "order":
            data["clips"].reverse()
        elif change == "target":
            data["target_duration_seconds"] = 9
        else:
            data["clips"][1]["start_seconds"] = "5"
        assert client.post(path + "/reply", json=data).status_code == 422
        assert client.get(path).json()["request"]["status"] == "pending"
        assert not studio.load("test").edit_scripts


def test_stale_request_and_clarification(studio):
    with TestClient(main.create_app()) as client:
        path = BASE + "/requests"
        body = {"instruction": "换成雪山"}
        first = client.post(path, json=body).json()["id"]
        reply = {"task": "clarify", "question": "缺少雪山，请补充素材。"}
        assert client.post(f"{path}/{first}/reply", json=reply).json()["status"] == "clarify"
        assert "script" not in client.get(f"{path}/{first}").json()
        second = client.post(path, json=body).json()["id"]
        project = studio.load("test")
        project.videos[0].shots[1].start_seconds = 4.5
        studio.save(project)
        assert client.post(f"{path}/{second}/reply", json=draft()).status_code == 422
        assert client.get(f"{path}/{second}").status_code == 409


def test_provider_retries_then_preserves_origin_and_excludes_paths(studio):
    wrong = draft()
    wrong["clips"][0]["shot"] = 19
    fake = SimulatedProvider(["", json.dumps(wrong), json.dumps(draft())])
    with TestClient(main.create_app(fake)) as client:
        result = client.post(BASE + "/plan", json={"instruction": "留四秒山林，避开海面"}).json()
        assert len(fake.calls) == 3
        messages, schema = fake.calls[-1]
        assert "镜头编号" in messages[-1]["content"]
        assert json.loads(messages[1]["content"])["shots"][1]["source"] == 1
        assert "private.mp4" not in str(messages) and "私密字幕" not in str(messages)
        assert "Draft" in schema["$defs"]
        metadata = result["metadata"]
        assert metadata["model"] == "test-double" and metadata["attempts"] == 3
        saved = client.post(BASE + "/timeline", json=metadata["plan"]).json()
        assert saved["metadata"]["parser"] == "language_model"


def test_provider_three_invalid_replies_fall_back_locally(studio):
    fake = SimulatedProvider(["{}"] * 3)
    with TestClient(main.create_app(fake)) as client:
        result = client.post(BASE + "/plan", json={"instruction": "第一个镜头"}).json()
        assert len(fake.calls) == 3
        assert result["metadata"]["parser"] == "local_rules"
        assert result["metadata"]["fallback"]
        assert not studio.load("test").planning_requests


def test_provider_clarification_does_not_generate_unrelated_clip(studio):
    fake = SimulatedProvider([json.dumps({"task":"clarify", "question":"请补充雪山画面"})])
    with TestClient(main.create_app(fake)) as client:
        response = client.post(BASE + "/plan", json={"instruction": "雪山"})
        assert response.status_code == 422
        assert response.json()["detail"] == "请补充雪山画面"
        assert "雪山" in json.loads(fake.calls[0][0][1]["content"])["candidates"]
        assert len(fake.calls) == 1


def test_complex_followup_is_not_guessed_by_rules(studio):
    with TestClient(main.create_app()) as client:
        response = client.post(BASE + "/plan", json={"instruction": "上一版开头再缩短一秒"})
        assert response.status_code == 422
        assert "请助手代拟" in response.json()["detail"]
        assert not studio.load("test").edit_scripts
