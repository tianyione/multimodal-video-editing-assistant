"""检查 FFmpeg 精确 seek 和最小裁剪导出。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.media_tools import probe_media
from backend.app.services.render_pipeline import render_trim


def main() -> int:
    source = ROOT / "data" / "baseline" / "results" / "oral_01" / "normalized.mp4"
    target = ROOT / "data" / "baseline" / "results" / "oral_01" / "trim_2_to_4.mp4"
    render_trim(source, target, 2.0, 4.0)
    metadata = probe_media(target)
    duration = float(metadata["format"]["duration"])
    result = {"source": str(source), "target": str(target), "requested_duration": 2.0, "actual_duration": duration, "seek_position": "after_input"}
    report = ROOT / "data" / "baseline" / "results" / "render_smoke_report.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    if abs(duration - 2.0) > 0.25:
        raise RuntimeError(f"裁剪时长偏差过大：{duration}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

