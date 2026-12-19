from pathlib import Path

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.project_pipeline import assign_transcripts_to_shots
from backend.app.services.search_pipeline import search_project
from backend.app.services.subtitle_pipeline import records_to_ass, update_subtitle, validate_subtitles
from backend.app.storage.project_store import ProjectStore


def test_project_store_round_trip(tmp_path: Path):
    store = ProjectStore(tmp_path)
    project = Project(
        project_id="p1",
        name="测试",
        videos=[
            Video(
                video_id="v1",
                source_path="x.mp4",
                shots=[Shot("shot_0001", 0, 2, description="海边日落")],
            )
        ],
    )
    store.save(project)
    loaded = store.load("p1")
    assert loaded.videos[0].shots[0].description == "海边日落"
    assert store.list()[0].project_id == "p1"


def test_lexical_search_returns_traceable_fallback_result():
    project = Project(
        project_id="p1",
        name="测试",
        videos=[Video(video_id="v1", source_path="x.mp4", shots=[Shot("s1", 0, 2, description="海边橙色日落，棕榈树剪影")])],
    )
    result = search_project(project, "橙色日落")
    assert result["strategy"] == "lexical_fallback"
    assert result["results"][0]["shot_id"] == "s1"


def test_subtitle_validation_edit_and_ass_export():
    records = [{"start": 0, "end": 1.2, "text": "第一句"}, {"start": 1.3, "end": 2.5, "text": "第二句"}]
    assert validate_subtitles(records) == []
    updated = update_subtitle(records, 0, text="修改后的第一句")
    assert updated[0]["text"] == "修改后的第一句"
    ass = records_to_ass(updated)
    assert "[Events]" in ass
    assert "修改后的第一句" in ass


def test_asr_records_are_aggregated_into_overlapping_shots():
    shots = [Shot("s1", 0, 2), Shot("s2", 2, 4)]
    assign_transcripts_to_shots(
        shots,
        [
            {"start": 0.1, "end": 1.0, "text": "第一段"},
            {"start": 1.8, "end": 2.2, "text": "跨镜头片段"},
            {"start": 3.0, "end": 3.5, "text": "第二段"},
        ],
    )
    assert shots[0].transcript == "第一段 跨镜头片段"
    assert shots[1].transcript == "第二段"

