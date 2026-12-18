from pathlib import Path

from backend.app.domain.edit_script import EditScript
from backend.app.services.edit_compiler import compile_edit_script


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


def test_compile_delete_silence_adds_audio_filter(tmp_path: Path):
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
    assert "-af" in args
    assert any("silenceremove" in item for item in args)
