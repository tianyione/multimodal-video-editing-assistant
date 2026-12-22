from backend.app.services.stage_cache import StageCache, asr_version


def test_stage_reuse_is_content_and_version_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_ASSISTANT_REUSE", "1")
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    source = first / "original.txt"
    source.write_text("original")
    names = [source.name]
    StageCache(tmp_path, first, "same").remember("asr", "zh", names)
    cache = StageCache(tmp_path, second, "same")
    assert not StageCache(tmp_path, second, "different").restore("asr", "zh", names)
    assert not cache.restore("asr", "en", names)
    assert not cache.restore("clip", "zh", names)
    assert cache.restore("asr", "zh", names)
    assert cache.hits == ["asr"]
    (second / source.name).write_text("edited")
    assert source.read_text() == "original"
    source.write_text("damaged")
    assert not cache.restore("asr", "zh", names)
    assert (second / source.name).read_text() == "edited"
    source.unlink()
    assert not cache.restore("asr", "zh", names)


def test_disabled_and_broken_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_ASSISTANT_REUSE", "1")
    first = tmp_path / "one"
    first.mkdir()
    (first / "s").write_text("s")
    StageCache(tmp_path, first, "same").remember("asr", 1, ["s"])
    monkeypatch.setenv("VIDEO_ASSISTANT_REUSE", "0")
    assert not StageCache(tmp_path, tmp_path/"two", "same").restore("asr", 1, ["s"])
    monkeypatch.setenv("VIDEO_ASSISTANT_REUSE", "1")
    next((tmp_path/"_reuse").glob("*.json")).write_text("broken")
    assert not StageCache(tmp_path, tmp_path/"two", "same").restore("asr", 1, ["s"])


def test_model_and_language_change(tmp_path):
    initial = asr_version(str(tmp_path), "zh")
    assert initial != asr_version(str(tmp_path), "en")
    (tmp_path / "model.bin").write_bytes(b"model")
    assert initial != asr_version(str(tmp_path), "zh")


def test_repeat_analysis_keeps_current_corrections(tmp_path, monkeypatch):
    from backend.app.domain.models import Subtitle
    from backend.app.services import project_pipeline as pipeline
    from backend.app.services.media_tools import run_ffmpeg

    monkeypatch.setenv("VIDEO_ASSISTANT_REUSE", "1")
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0")
    monkeypatch.setenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR", "1")
    monkeypatch.setattr(pipeline, "detect_transnet", lambda path: [])
    monkeypatch.setattr(pipeline, "detect_pyscenedetect", lambda path: [])
    calls = []

    def transcribe(source, folder, **kwargs):
        calls.append(source)
        folder.mkdir()
        folder.joinpath("subtitle.srt").write_text("auto")
        records = [dict(start=0, end=0.8, text="auto")]
        pipeline.write_json(folder / "transcript.json", records)
        return records

    monkeypatch.setattr(pipeline, "run_isolated_asr", transcribe)
    source = tmp_path / "sample.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=blue:s=160x90:d=1", "-f", "lavfi",
                "-i", "sine=duration=1", "-c:v", "libx264", "-c:a", "aac", str(source)])
    project = pipeline.new_project("demo")
    v = pipeline.new_video(str(source))
    pipeline.process_video(project, v, tmp_path)
    v.subtitles = [Subtitle("one", "edited", 0, 0.8)]
    v.metadata["subtitle_edit_status"] = "saved"
    result = pipeline.process_video(project, v, tmp_path)
    assert result["cache_hits"] == ["normalize", "shot_detection", "representative_frames"]
    assert v.shots[0].transcript == "edited"
    other = pipeline.new_video(str(source))
    assert "asr_subtitles" in pipeline.process_video(project, other, tmp_path)["cache_hits"]
    assert other.shots[0].transcript == "auto" and len(calls) == 1
