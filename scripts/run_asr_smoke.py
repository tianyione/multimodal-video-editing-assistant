"""在隔离 ASR 环境中验证真实语音、词级时间戳和 SRT 输出。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.asr_pipeline import transcribe_to_srt


def main() -> int:
    source = ROOT / "data" / "baseline" / "raw" / "speech_en.wav"
    output_dir = ROOT / "data" / "baseline" / "results" / "asr_smoke"
    output_dir.mkdir(parents=True, exist_ok=True)
    records, srt = transcribe_to_srt(source, model_name="tiny", language="en")
    (output_dir / "transcript.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "subtitle.srt").write_text(srt, encoding="utf-8")
    print(output_dir)
    print(f"segments={len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

