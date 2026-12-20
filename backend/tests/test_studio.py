from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.domain.models import Project, Shot, TaskStatus, Video
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.studio_plan import Plan, make_script, parse_instruction
from backend.app.storage.project_store import ProjectStore


@pytest.fixture
def project():
    return Project("demo", "测试", videos=[
        Video(str(i), f"{i}.mp4", duration_seconds=16, shots=[Shot("s1", 0, 16)],
              status=TaskStatus.SUCCESS) for i in (1, 2)
    ])


def test_semantic_selection_order_and_overlap(project):
    def lookup(q):
        return [{"video_id": {"森林": "2", "瀑布": "2", "海边日落": "1"}[q], "shot_id": "s1"}]

    plan = parse_instruction(project, "帮我把森林、瀑布和海边日落的镜头找出来，按照这个顺序拼接成一段十五秒的风景视频，镜头之间使用淡入淡出转场，导出1080p", lookup)
    assert [p.video_id for p in plan.segments] == ["2", "1"]
    assert plan.segments[0].end == 7.75
    assert plan.resolution == "1080p"
    script = make_script(project, plan)
    assert script.metadata["duration"] == plan.target == 15
    assert [op["op"] for op in script.clips] == ["SELECT", "TRIM", "SELECT", "TRIM", "CONCAT", "EXPORT"]


@pytest.mark.parametrize("instruction,times", [
    ("第一个视频前3秒和第二个视频后4秒", [(0,3), (12,16)]),
    ("第一个视频取0到2秒和第3秒到第5秒", [(0,2), (3,5)]),
    ("第2个镜头和第1个镜头各取三秒", [(0,3), (0,3)]),
    ("所有视频各取3秒", [(0,3), (0,3)]),
])
def test_explicit_selection(project, instruction, times):
    plan = parse_instruction(project, instruction, None)
    make_script(project, plan)
    assert [(p.start, p.end) for p in plan.segments] == times


@pytest.mark.parametrize("instruction", ["第3个镜头", "第一个视频前22秒", "第一个视频截取3到2秒",
                                         "所有视频各取1秒，2秒交叉淡化", "视频加字幕", "第一个视频截取15到18秒"])
def test_reject_impossible_edits(project, instruction):
    with pytest.raises(ValueError):
        make_script(project, parse_instruction(project, instruction, None))


def test_export_scoped_to_project_and_restore(monkeypatch, tmp_path: Path):
    from backend.app import config, main
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    store = ProjectStore(tmp_path / "projects")
    with TestClient(main.create_app()) as client:
        pid = client.post("/projects", json={"name": "回归"}).json()["project_id"]
        base = f"/projects/{pid}"
        for i, color in enumerate(["blue", "green"]):
            source = tmp_path / f"source{i}.mp4"
            args = ["-f", "lavfi", "-i", f"color={color}:s=160x100:d=2"]
            if i:
                args.extend(["-f", "lavfi", "-i", "sine=d=2"])
            run_ffmpeg([*args, "-c:v", "libx264", str(source)])
            with source.open("rb") as media:
                result = client.post(base + "/videos", files={"file": media})
            assert result.status_code == 200
            video_id = result.json()["video"]["video_id"]
            assert client.get(f"{base}/videos/{video_id}/media", headers={"Range":"bytes=0-1"}).status_code == 206
        # 仅替代耗时的模型推理，保留真实的上传、编译、渲染、下载及项目恢复。
        project = store.load(pid)
        for video in project.videos:
            video.status = TaskStatus.SUCCESS
            video.shots = [Shot("s1", 0, 2)]
        store.save(project)
        plan = client.post(base + "/plan", json={"instruction":"所有视频各取1秒，交叉淡化，导出480p"}).json()["metadata"]["plan"]
        invalid = Plan(**plan)
        invalid.segments[0].video_id = "other"
        assert client.post(base + "/exports", json=invalid.model_dump()).status_code == 422
        response = client.post(base + "/exports", json=plan)
        assert response.status_code == 202
        for _ in range(150):
            task = client.get("/tasks/" + response.json()["task_id"]).json()
            if task["status"] in ("success", "failed"):
                break
            time.sleep(0.1)
        assert task["status"] == "success", task
        output = client.get(base).json()["edit_scripts"][-1]["metadata"]["output"]
        assert abs(output["duration"] - 1.5) < 0.05 and output["audio"]
        url = base + "/exports/" + output["id"]
        assert client.get(url).content == client.get(url + "?download=true").content
        assert client.get(base + "/exports/wrong").status_code == 404
