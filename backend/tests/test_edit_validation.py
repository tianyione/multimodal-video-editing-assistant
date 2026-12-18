from backend.app.domain.edit_script import EditScript
from backend.app.services.edit_validation import validate_edit_script


def test_export_must_be_last():
    result = validate_edit_script(EditScript("demo", [{"op": "EXPORT"}, {"op": "SELECT"}]))
    assert not result.valid
    assert any(issue.category == "依赖顺序" for issue in result.issues)


def test_trim_cannot_exceed_source_duration():
    result = validate_edit_script(
        EditScript("demo", [{"op": "SELECT"}, {"op": "TRIM", "start_seconds": 0, "end_seconds": 12}, {"op": "EXPORT"}]),
        source_duration=10,
    )
    assert not result.valid
    assert any(issue.category == "越界" for issue in result.issues)


def test_each_select_needs_trim():
    result = validate_edit_script(EditScript("demo", [{"op": "SELECT", "start_seconds": 0, "end_seconds": 2}, {"op": "EXPORT"}]))
    assert not result.valid
    assert any(issue.category == "完整性" for issue in result.issues)


def test_invalid_export_format_is_rejected():
    result = validate_edit_script(
        EditScript(
            "demo",
            [
                {"op": "SELECT", "start_seconds": 0, "end_seconds": 2},
                {"op": "TRIM", "start_seconds": 0, "end_seconds": 2},
                {"op": "EXPORT", "format": "avi"},
            ],
        )
    )
    assert not result.valid
    assert any(issue.path.endswith("format") for issue in result.issues)

