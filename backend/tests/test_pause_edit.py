import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.domain.models import Project, Shot, Subtitle, TaskStatus, Video
from backend.app.services import instruction_planner, studio_plan
from backend.app.services.edit_validation import validate_edit_script
from backend.app.services.media_tools import probe_media, run_ffmpeg
from backend.app.services.pause_edit import collapse_time, detect_block, kept_ranges, select_cuts
from backend.app.services.studio_render import compile_timeline, render_timeline


def test_vad_preserves_quiet_edges_and_audible_interruption(monkeypatch):
    speech = [{"start": 1600, "end": 16000}, {"start": 32000, "end": 48000}]
    fake = SimpleNamespace(get_speech_timestamps=lambda audio, **kw: speech)
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", fake)
    audio = np.zeros(64000, dtype=np.float32)
    assert list(detect_block(audio)) == [(1.2, 1.8)]
    audio[24000:24640] = .2
    assert list(detect_block(audio)) == []
    speech.clear()
    assert list(detect_block(audio)) == []


@pytest.fixture
def spoken(monkeypatch):
    monkeypatch.setattr(studio_plan, "find_pauses", lambda _: ((1, 2), (4, 5)))
    video = Video("v", "voice.mp4", duration_seconds=7, status=TaskStatus.SUCCESS,
                  metadata={"has_audio": True}, shots=[Shot("s1", 0, 7)],
                  subtitles=[Subtitle("a", "句中停顿", .2, 3), Subtitle("b", "第二句", 5.1, 6.8)])
    return Project("test", "test", videos=[video])


def test_internal_pause_keeps_caption_whole(spoken):
    plan = studio_plan.parse_instruction(spoken, "缩短停顿，配上中文字幕", None)
    assert not plan.mute and plan.remove_pauses
    plan.target = 5
    script = studio_plan.make_script(spoken, plan)
    assert script.metadata["duration"] == 5
    assert script.metadata["pauses"] == {"count": 2, "seconds": 2}
    assert script.metadata["captions"] == [
        {"start": .2, "end": 2, "text": "句中停顿"},
        {"start": 3.1, "end": 4.8, "text": "第二句"}]
    assert validate_edit_script(script, 7).valid
    args = compile_timeline(spoken, script, Path("demo.mp4"))
    assert args.count("-i") == 1
    graph = args[args.index("-filter_complex")+1]
    assert graph.count("between(n,25,49)+between(n,100,124)") == 2
    assert "asetnsamples=n=1920:p=0" in graph
    assert "silenceremove" not in " ".join(args)
    assert args[args.index("-ss")+1] == "0.0"


def test_keep_a_pause_and_roundtrip(spoken):
    plan = studio_plan.parse_instruction(spoken, "缩短停顿，加字幕", None)
    plan.keep_pauses.append(studio_plan.KeptPause(video_id="v", start=1, end=2))
    script = studio_plan.make_script(spoken, plan)
    assert script.metadata["pauses"] == {"count": 1, "seconds": 1}
    assert script.metadata["captions"][0]["end"] == 3
    assert script.metadata["captions"][1]["end"] == 5.8
    assert [s["kept"] for s in script.metadata["pause_suggestions"]] == [True, False]
    restored = studio_plan.Plan(**script.metadata["plan"])
    assert studio_plan.make_script(spoken, restored).clips == script.clips


def test_real_ffmpeg_pause_with_crossfade(spoken, tmp_path):
    src = tmp_path / "sample.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=160x90:r=24000/1001:d=7",
                "-f", "lavfi", "-i", "sine=frequency=380:duration=7", "-c:v", "libx264", str(src)])
    spoken.videos[0].source_path = str(src)
    plan = studio_plan.parse_instruction(spoken, "第1个视频和第1个视频，缩短停顿，交叉淡化，加字幕，导出480p", None)
    script = studio_plan.make_script(spoken, plan)
    result = render_timeline(spoken, script, tmp_path)
    media = probe_media(tmp_path / spoken.project_id / (result["id"] + ".mp4"))
    assert result["subtitle_count"] == 4
    assert len(media["streams"]) == 2
    assert all(abs(float(s["duration"]) - 9.5) <= .041 for s in media["streams"])


def test_fade_only_between_original_clips(spoken):
    plan = studio_plan.parse_instruction(spoken, "第1个视频和第1个视频，缩短停顿，交叉淡化，加字幕", None)
    script = studio_plan.make_script(spoken, plan)
    assert script.metadata["duration"] == 9.5
    assert script.metadata["captions"][-1]["end"] == 9.3
    args = compile_timeline(spoken, script, Path("demo.mp4"))
    graph = args[args.index("-filter_complex")+1]
    assert graph.count("xfade=") == graph.count("acrossfade=") == 1
    assert graph.count("aselect=") == 2
    assert "offset=4.500000" in graph


def test_short_clip_and_protected_words():
    cue = Subtitle("id", "小声说话", .4, 4, words=[{"start": 1.4, "end": 1.6, "word": "说"}])
    assert not select_cuts([(1, 2)], 0, 4, [cue])
    assert not select_cuts([(1, 2)], 0, 4, [Subtitle("b", "短句", 1.3, 1.5)])
    assert not select_cuts([(1, 2)], .9, 4)
    assert not select_cuts([(1, 2)], 0, 2.1)
    assert list(kept_ranges(1, 5, [(2, 4)])) == [(1, 2), (4, 5)]
    assert collapse_time(3, [(2, 4)]) == 2


def test_no_audio_and_default_do_not_run_detection(monkeypatch, spoken):
    monkeypatch.setattr(studio_plan, "find_pauses", lambda _: pytest.fail("不应分析"))
    normal = studio_plan.parse_instruction(spoken, "第1个视频，静音", None)
    assert normal.mute and not normal.remove_pauses
    assert studio_plan.make_script(spoken, normal).metadata["duration"] == 7
    spoken.videos[0].metadata["has_audio"] = False
    plan = studio_plan.parse_instruction(spoken, "第1个视频，删除静音", None)
    assert not plan.mute
    assert studio_plan.make_script(spoken, plan).metadata["pauses"]["count"] == 0


@pytest.mark.parametrize("text", ["不要删除静音", "不缩短停顿", "第一个视频，不要去掉停顿"])
def test_no_negative_silence_command(spoken, text):
    with pytest.raises(ValueError):
        studio_plan.parse_instruction(spoken, text, None)


@pytest.mark.parametrize("start,end", [(0, 1), (1, 7), (4, 3), (float("nan"), 3), (None, 2)])
def test_invalid_cut_times_rejected(spoken, start, end):
    script = studio_plan.make_script(spoken, studio_plan.parse_instruction(spoken, "删除静音段", None))
    script.clips[-2]["cuts"][0].update(start=start, end=end)
    assert not validate_edit_script(script, 7).valid


def test_language_model_can_request_detection_but_not_choose_gaps(spoken):
    planner = instruction_planner
    record = planner.new_request(spoken, planner.Instruction(instruction="剪掉停顿"))
    ops = [{"op": "SELECT", "shot": 1, "label": "访谈"},
           {"op": "TRIM", "start_seconds": 0, "end_seconds": 7},
           {"op": "DELETE_SILENCE"},
           {"op": "EXPORT", "mute": False, "resolution": "720p", "format": "mp4"}]
    reply = planner.Draft(task="compose", target_duration_seconds=5, clips=ops)
    assert planner.to_plan(spoken, record, reply).remove_pauses
    ops[2]["cuts"] = []
    with pytest.raises(ValueError):
        planner.Draft(task="compose", target_duration_seconds=5, clips=ops)
