from pathlib import Path

from backend.app.services.visual_describer import build_visual_describer


def test_rule_visual_describer_returns_traceable_low_confidence_result():
    frame = next(Path("data/real_samples/results").glob("*/frames/*.jpg"))
    result = build_visual_describer().describe([frame])[0]
    assert result.provider == "local_rule_fallback"
    assert 0 < result.confidence < 0.5
    assert result.frame_path == str(frame)
    assert result.text
