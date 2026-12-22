from pathlib import Path

from backend.app.domain.edit_script import EditScript
from backend.app.services.edit_compiler import compile_edit_script
from backend.app.services import render_pipeline


def test_compile_single_clip_places_seek_after_input(tmp_path: Path):
    source = Path("data/baseline/results/oral_01/normalized.mp4")
    target = tmp_path / "clip.mp4"
    script = EditScript(
        "compose",
        [
            {"op": "SELECT", "start_seconds": 1, "end_seconds": 3},
            {"op": "TRIM", "start_seconds": 1, "end_seconds": 3},
            {"op": "EXPORT", "format": "mp4"},
        ],
    )
    args = compile_edit_script(script, source, target)
    assert args.index("-i") < args.index("-ss")
    assert args[-1] == str(target)


def test_compile_multiple_clips_uses_concat_filter(tmp_path: Path):
    source = Path("data/baseline/results/oral_01/normalized.mp4")
    target = tmp_path / "multi.mp4"
    script = EditScript(
        "compose",
        [
            {"op": "SELECT", "start_seconds": 0, "end_seconds": 1},
            {"op": "TRIM", "start_seconds": 0, "end_seconds": 1},
            {"op": "SELECT", "start_seconds": 2, "end_seconds": 3},
            {"op": "TRIM", "start_seconds": 2, "end_seconds": 3},
            {"op": "CONCAT", "transition": "cut"},
            {"op": "EXPORT", "format": "mp4"},
        ],
    )
    args = compile_edit_script(script, source, target)
    assert "-filter_complex" in args
    assert any("concat=n=2" in item for item in args)


def test_compile_delete_silence_cuts_both_tracks(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.app.services.edit_compiler.find_pauses", lambda _: [(0.6, 1.4)])
    source = Path("data/baseline/results/oral_01/normalized.mp4")
    target = tmp_path / "silence_removed.mp4"
    script = EditScript(
        "compose",
        [
            {"op": "SELECT", "start_seconds": 0, "end_seconds": 2},
            {"op": "TRIM", "start_seconds": 0, "end_seconds": 2},
            {"op": "DELETE_SILENCE"},
            {"op": "EXPORT", "format": "mp4"},
        ],
    )
    args = compile_edit_script(script, source, target)
    graph = args[args.index("-filter_complex") + 1]
    assert "[0:v]trim=start=1.400:end=2.000" in graph
    assert "[0:a]atrim=start=1.400:end=2.000" in graph
    assert "silenceremove" not in graph


def test_render_edit_script_runs_ffmpeg_and_checks_output(tmp_path: Path, monkeypatch):
    target = tmp_path / "rendered.mp4"
    monkeypatch.setattr(
        render_pipeline,
        "compile_edit_script",
        lambda script, source, output, shots=None: ["-y", "-i", str(source), str(output)],
    )

    def fake_run(args):
        Path(args[-1]).write_bytes(b"rendered")

    monkeypatch.setattr(render_pipeline, "run_ffmpeg", fake_run)
    monkeypatch.setattr(render_pipeline, "probe_media", lambda path: {"format": {"duration": "2.5"}})

    result = render_pipeline.render_edit_script({}, "source.mp4", target)

    assert result["status"] == "success"
    assert result["duration_seconds"] == 2.5
    assert result["size_bytes"] == len(b"rendered")
    assert result["args"][-1] == str(target)
