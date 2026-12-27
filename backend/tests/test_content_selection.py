"""中文指令和镜头清理回归，使用自建数据，无需在线模型。"""

import numpy as np
import pytest
import cv2
from fastapi.testclient import TestClient

from backend.app.domain.models import Project, Shot, Subtitle, TaskStatus, Video
from backend.app.services import search_pipeline
from backend.app.services.content_selection import confident, dialogue_ranges, duplicate_visual, fingerprint
from backend.app.services.index_pipeline import build_clip_indices
from backend.app.services.shot_pipeline import merge_boundaries, refine_boundaries
from backend.app.services.studio_plan import SCENES, parse_instruction
from backend.app.storage.project_store import ProjectStore


@pytest.fixture
def speech():
    lines = ["欢迎大家。", "小时候过端午节，", "家里特别热闹。", "过端午节，", "要吃粽子！",
             "换个话题。", "又到了端午节。"]
    return Video("v", "example.mp4", duration_seconds=14, status=TaskStatus.SUCCESS,
                 shots=[Shot("s", 0, 14, transcript=" ".join(lines))],
                 subtitles=[Subtitle(str(i), t, 2*i, 2*i+1.7) for i, t in enumerate(lines)])


@pytest.fixture
def api(tmp_path, monkeypatch, speech):
    from backend.app import config, main
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0")
    ProjectStore(tmp_path / "projects").save(Project("test", "内容选取", videos=[speech]))
    with TestClient(main.create_app()) as client:
        yield client


def test_all_dialogue(api):
    r = api.post("/projects/test/plan", json={"instruction":
        "帮我剪出两位老人谈论端午节的所有内容，保留完整的对话，删除多余的停顿，保留原声，加上中文字幕，导出720p视频。"})
    meta = r.json()["metadata"]
    plan = meta["plan"]
    assert plan["remove_pauses"] and not plan["mute"] and plan["resolution"] == "720p"
    assert [(s["start"], s["end"]) for s in plan["segments"]] == [(1.85, 9.85), (11.85, 13.86)]
    assert len(meta["captions"]) == 5
    assert all("换个话题" not in c["text"] for c in meta["captions"])


@pytest.mark.parametrize("query", ["端午节和端午节", "端阳节", "家里特别热闹", "剪出聊到端午的片段"])
def test_expand_deduplicate(api, query):
    plan = api.post("/projects/test/plan", json={"instruction": query}).json()["metadata"]["plan"]
    assert len(plan["segments"]) == 1
    assert plan["segments"][0]["start"] == 1.85


@pytest.mark.parametrize("query", ["端午节赛龙舟", "过中秋节", "端午节，静音，保留原声", "端午节，剪成2秒",
                                   "端午节和外星人", "第一个视频提到火星的对白", "所有视频里提到火星的对白"])
def test_no_spurious_edit(api, query):
    r = api.post("/projects/test/plan", json={"instruction": query})
    assert r.status_code == 422 and "metadata" not in r.json()


def test_explicit_repeat(api):
    plan = api.post("/projects/test/plan", json={"instruction": "端午节播放两遍"}).json()["metadata"]["plan"]
    assert len(plan["segments"]) == 2 and plan["segments"][0] == plan["segments"][1]


def test_word_gap(speech):
    speech.subtitles[1].words = [dict(end=3)]
    speech.subtitles[2].words = [dict(start=4)]
    assert dialogue_ranges(speech, "家里")[0]["start"] == 3.85


def test_short_source_redistribution(speech):
    short = Video("b", "b.mp4", duration_seconds=2, status=TaskStatus.SUCCESS, shots=[Shot("b", 0, 2)])
    project = Project("p", "时长", videos=[short, speech])
    plan = parse_instruction(project, "所有视频剪成10秒，交叉淡化", None)
    assert [s.end for s in plan.segments] == [2, 8.5]


def test_visual_evidence():
    row = dict(description="森林里的瀑布", score=0.99, image_score=0.21, semantic_score=1)
    assert confident(row, "树林飞瀑", SCENES)
    assert not confident(row, "雪山", SCENES)
    assert not confident(row, "瀑布旁边的火箭", SCENES)
    a, b = np.array([1., 0.]), np.array([0., 1.])
    prev = [(a, np.zeros(5))]
    assert not duplicate_visual((b, np.zeros(5)), prev)
    assert not duplicate_visual((a, np.ones(5)*30), prev)
    assert duplicate_visual((a, np.ones(5)), prev)


def test_source_filename_hint_resolves_composite_scene_without_bypassing_score():
    row = {
        "description": "蓝色画面，中等细节的连续画面。具体主体和动作需要视觉模型复核。",
        "visual_check": {"supported": False, "scores": {"beach": 0.245, "sunset": 0.255, "sunrise": 0.265}},
        "source_hint": "mixkit_sunset_beach_2168.mp4",
        "clip_score": 0.45,
        "semantic_score": 0.92,
    }
    assert confident(row, "海边日落", SCENES)
    assert not confident(row, "海边日落火箭", SCENES)


def test_fingerprint_reuses_search_index_bundle_cache(tmp_path):
    class Provider:
        metadata = {"provider": "test", "dimension": 2, "normalized": True}

        def encode_images(self, paths):
            return np.asarray([[1.0, 0.0] for _ in paths], dtype="float32")

        def encode_texts(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype="float32")

    frame = tmp_path / "shot.jpg"
    cv2.imwrite(str(frame), np.zeros((32, 32, 3), dtype=np.uint8))
    indices = build_clip_indices([str(frame)], ["red scene"], tmp_path / "indices", Provider(), record_ids=["s1"])
    video = Video("v", "video.mp4", duration_seconds=2, shots=[
        Shot("s1", 0, 2, representative_frame=str(frame), metadata={"clip_index_row": 0})
    ], metadata={
        "clip_image_index_path": indices["image_index_path"],
        "clip_text_index_path": indices["text_index_path"],
        "clip_index_metadata_path": indices["metadata_path"],
    })

    search_pipeline.clear_clip_index_cache(reset_stats=True)
    assert fingerprint(video, video.shots[0]) is not None
    assert fingerprint(video, video.shots[0]) is not None
    stats = search_pipeline.clip_index_cache_stats()
    assert stats["loads"] == 1 and stats["hits"] == 1


@pytest.mark.parametrize("levels,edges,expected", [
    ([0, 18, 40, 60, 82, 100, 125], [0, 5], [0]),
    ([90]*12 + [255]*3 + [90]*10, [0, 12, 15], [0]),
    ([90]*12 + [125]*3 + [90]*10, [0, 12, 15], [0, 12, 15]),
])
def test_short_shots(monkeypatch, levels, edges, expected):
    class Capture:
        def set(self, key, i):
            self.i = i

        def read(self):
            self.i += 1
            return True, np.full((16, 16, 3), levels[self.i-1], np.uint8)

        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", lambda path: Capture())
    assert merge_boundaries([{"start_frame": 4}], []) == [0]
    refined, decisions = refine_boundaries("demo", edges, len(levels), 25)
    assert refined == expected and decisions


def test_unique_dialogue_skips_image_encoder(api, monkeypatch):
    def unexpected():
        pytest.fail("唯一对白命中不应加载图像检索模型")

    monkeypatch.setattr("backend.app.studio.build_clip_provider", unexpected)
    rows = api.get("/projects/test/candidates", params={"q": "端午节"}).json()
    assert len(rows) == 1 and len(rows[0]["ranges"]) == 2
    assert rows[0]["strategy"] == "subtitle_phrase"
    result = api.post("/projects/test/plan", json={"instruction": "端午节的所有对白，加中文字幕"})
    assert result.is_success and len(result.json()["metadata"]["plan"]["segments"]) == 2


def test_ambiguous_dialogue_keeps_ranking(speech, tmp_path, monkeypatch):
    from copy import deepcopy
    from backend.app import config, main, studio
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0")
    copy = deepcopy(speech)
    copy.video_id = "second"
    ProjectStore(tmp_path / "projects").save(Project("test", "同词", videos=[speech, copy]))
    calls = []
    monkeypatch.setattr(studio, "build_clip_provider", lambda: calls.append(True))
    with TestClient(main.create_app()) as client:
        result = client.post("/projects/test/plan", json={"instruction": "端午节的所有对白"})
        assert result.is_success and len(result.json()["metadata"]["plan"]["segments"]) == 4
        assert calls == [True]


def test_long_sentence_crosses_subtitle_and_old_limit():
    rows = ["今天我们讨论研究", "下面重点谈到人工", "智能发展问题。"]
    v = Video("v","local.mp4",duration_seconds=25,
              subtitles=[Subtitle(str(i), text, 9*i, min(25,9*i+9)) for i,text in enumerate(rows)])
    hits = dialogue_ranges(v, "人工智能")
    assert len(hits)==1 and "人工智能发展问题。" in hits[0]["text"]
    v.subtitles[1].text += "。"
    assert not dialogue_ranges(v,"人工智能")


def test_segmentation_uses_word_time_not_display_break():
    from backend.app.services.subtitle_pipeline import split_word_timestamps
    text = "前面有很多铺垫内容需要过滤今天进入下一个议题我们介绍互联网医院工作模式和服务水平接下来换个方向"
    words = [dict(word=c,start=i*.5,end=(i+1)*.5) for i,c in enumerate(text)]
    v = Video("v","local.mp4",duration_seconds=len(text)*.5)
    v.subtitles = [Subtitle(str(i),r["text"],r["start"],r["end"],words=r["words"])
                   for i,r in enumerate(split_word_timestamps(words,max_chars=10))]
    hit = dialogue_ranges(v, "互联网医院")[0]
    assert hit["text"] == "我们介绍互联网医院工作模式和服务水平"
