import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.domain.models import Project, Shot, Subtitle, TaskStatus, Video
from backend.app.services import instruction_planner as planner
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.search_pipeline import _score, _rank
from backend.app.services.studio_plan import make_script, parse_instruction
from backend.app.services.subtitle_pipeline import (
    records_to_ass, split_word_timestamps, update_subtitle, validate_subtitles,
)
from backend.app.storage.project_store import ProjectStore
from scripts.evaluate_retrieval_corpus import load_annotations


@pytest.mark.parametrize("hits", [["0", "0"], ["unknown"], ["0", "1"], []])
def test_ambiguous_frame_benchmark_rejected(tmp_path, hits):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(dict(data_role="engineering_development_sample",
                                    descriptions={"0": "例"},
                                    queries=[dict(id="q", query="示例", relevant=hits)])))
    with pytest.raises(ValueError):
        load_annotations(path, set("012345"))


def example():
    return Project("example", "字幕", videos=[Video(
        "a", "a.mp4", duration_seconds=4, status=TaskStatus.SUCCESS,
        shots=[Shot("s1", 0, 4, transcript="开头 结尾")],
        subtitles=[Subtitle("one", "开头", 0, 2), Subtitle("two", "结尾", 2, 4)]
    )])


def test_reordered_captions_meet_at_fade_midpoint():
    project = example()
    plan = parse_instruction(project, "取2到4秒和0到2秒，交叉淡化，配上中文字幕", None)
    script = make_script(project, plan)
    assert [op["op"] for op in script.clips[-3:]] == ["CONCAT", "SUBTITLE", "EXPORT"]
    assert script.metadata["captions"] == [
        {"start": 0, "end": 1.75, "text": "结尾"}, {"start": 1.75, "end": 3.5, "text": "开头"}
    ]
    assert not parse_instruction(project, "前2秒，不要字幕", None).subtitles


def test_assistant_and_word_cut():
    project = example()
    project.videos[0].subtitles[0].words = [
        {"start": 0, "end": 1, "word": "开"}, {"start": 1, "end": 2, "word": "头"}]
    req = planner.new_request(project, planner.Instruction(instruction="只保留第二秒配上字幕"))
    ops = [{"op": "SELECT", "shot": 1, "label": "第二秒"},
           {"op": "TRIM", "start_seconds": 1, "end_seconds": 2},
           {"op": "SUBTITLE", "source": "project"},
           {"op": "EXPORT", "format": "mp4", "resolution": "720p", "mute": False}]
    draft = planner.Draft(task="compose", target_duration_seconds=1, clips=ops)
    plan = planner.to_plan(project, req, draft)
    req.update(status="ready", origin={"parser": "chat_assisted"}, plan=plan.model_dump())
    project.planning_requests[req["id"]] = req
    assert make_script(project, plan).metadata["captions"] == [{"start": 0, "end": 1, "text": "头"}]
    draft.clips.reverse()
    with pytest.raises(ValueError):
        planner.to_plan(project, req, draft)


@pytest.mark.parametrize("bad", [None, {}, {"start": -1, "end": 1, "text": "坏"},
                                  {"start": 0, "end": 3, "text": "越界"},
                                  {"start": 0, "end": "nan", "text": "坏"}])
def test_invalid_caption_input(bad):
    assert validate_subtitles([bad], duration=2)


def test_edited_word_timing_invalidated_and_plain_text_escaped():
    records = [{"start": 0, "end": 1, "text": "原文", "words": [{"word": "原文"}]}]
    result = update_subtitle(records, 0, text="{\\i1}你好\n第二行")
    assert result[0]["words"] == []
    assert r"｛＼i1｝你好\N第二行" in records_to_ass(result)


def test_segmenter_splits_before_overflow():
    words = [dict(word=s, start=i, end=i+1) for i, s in enumerate(["河南", "贵阳", "说话"])]
    assert [r["text"] for r in split_word_timestamps(words, max_chars=5)] == ["河南贵阳", "说话"]


def test_exact_phrase_not_assembled_across_fields():
    assert _score("海边日落", Shot("a", 0, 3, description="海边", transcript="日落")) < 0.98


def test_mixed_modalities_and_missing_index():
    rows = [dict(video_id="v", shot_id=str(i), image_score=image, text_score=text,
                 weights={"image": weight, "text": 1-weight}, lexical_score=lexical)
            for i, (image, text, weight, lexical) in enumerate([
                (0.11, 0.91, 0.3, 0), (0.31, 0.91, 0.7, 0.5), (None, None, 0.3, 1)])]
    _rank(rows, False)
    assert [r["shot_id"] for r in rows] == ["2", "1", "0"]


def test_import_edit_search_and_real_export(tmp_path, monkeypatch):
    from backend.app import config, main
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0")
    project = example()
    video = project.videos[0]
    source = tmp_path / "中文 素材.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=black:s=160x90:d=4", "-c:v", "libx264", str(source)])
    video.source_path = str(source)
    ProjectStore(tmp_path / "projects").save(project)
    base = "/projects/example"
    url = base + "/videos/a/subtitles"
    with TestClient(main.create_app()) as client:
        assert client.post(url+"/import", json={"records": [None]}).status_code == 400
        assert client.put(url+"/two", json={"end_seconds": 5}).status_code == 400
        assert client.put(url+"/two", json={"text": "中原官话"}).is_success
        row = client.get(base+"/candidates", params={"q": "中原官话"}).json()[0]
        assert row["cue"] == {"start": 2, "end": 4, "text": "中原官话"}
        plan = client.post(base+"/plan", json={"instruction": "中原官话，加字幕"}).json()["metadata"]["plan"]
        assert plan["segments"][0]["start"] == 2
        job = client.post(base+"/exports", json=plan).json()
        for _ in range(150):
            result = client.get("/tasks/"+job["task_id"]).json()
            if result["status"] in ("success", "failed"):
                break
            time.sleep(0.1)
        assert result["status"] == "success", result
        out = result["result"]["metadata"]["output"]
        assert out["subtitle_count"] == 1
        link = base+"/exports/"+out["id"]+"/subtitles/"
        assert client.get(link+"srt").text.splitlines()[1:3] == ["00:00:00,000 --> 00:00:02,000", "中原官话"]
        assert "中原官话" in client.get(link+"ass").text
        assert client.get(link+"mp4").status_code == 404
