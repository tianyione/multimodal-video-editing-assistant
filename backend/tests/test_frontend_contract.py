from pathlib import Path

from scripts.check_studio_ui import check_contract


ROOT = Path(__file__).resolve().parents[2]


def test_formal_five_zone_ui_contract_passes():
    assert check_contract() == []


def test_formal_five_zone_ui_contract_reports_missing_marker(tmp_path):
    index = tmp_path / "index.html"
    script = tmp_path / "studio.js"
    index.write_text((ROOT / "frontend" / "index.html").read_text(encoding="utf-8").replace("素材库", "素材区"), encoding="utf-8")
    script.write_text((ROOT / "frontend" / "studio.js").read_text(encoding="utf-8"), encoding="utf-8")
    errors = check_contract(index, script)
    assert any("素材上传与预览区" in error for error in errors)
