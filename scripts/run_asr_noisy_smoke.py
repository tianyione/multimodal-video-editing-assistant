"""为公开许可语音样本叠加受控白噪声并运行隔离 Faster-Whisper。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.isolated_asr import run_isolated_asr
from backend.app.services.media_tools import probe_media, run_ffmpeg


def main() -> int:
    parser = argparse.ArgumentParser(description="ASR 含噪工程冒烟")
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data/real_samples/stage1_results/audio_samples/wikimedia_wp25post1/normalized.mp4",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/cache/asr_noisy_smoke")
    parser.add_argument("--noise-amplitude", type=float, default=0.02)
    parser.add_argument("--model", default="tiny")
    args = parser.parse_args()
    if not args.source.exists():
        raise FileNotFoundError(args.source)
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_metadata = probe_media(args.source)
    duration = float(source_metadata.get("format", {}).get("duration", 0) or 0)
    noisy = args.output_root / f"{args.source.stem}_noisy.mp4"
    run_ffmpeg(
        [
            "-y", "-i", str(args.source),
            "-f", "lavfi", "-i",
            f"anoisesrc=color=white:duration={duration:.3f}:sample_rate=44100:amplitude={args.noise_amplitude}",
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest", str(noisy),
        ]
    )
    records = run_isolated_asr(noisy, args.output_root / "asr", model=args.model)
    report = {
        "schema_version": "asr-noisy-smoke-0.1",
        "data_role": "engineering_development_sample",
        "source": str(args.source),
        "noisy_source": str(noisy),
        "source_duration_seconds": duration,
        "noisy_duration_seconds": float(probe_media(noisy).get("format", {}).get("duration", 0) or 0),
        "noise_amplitude": args.noise_amplitude,
        "model": args.model,
        "asr_environment": "video-assistant-asr",
        "status": "success",
        "segment_count": len(records),
        "first_segment": records[0] if records else None,
        "last_segment": records[-1] if records else None,
        "notes": ["样本为公开许可英文语音，仅用于含噪运行链路冒烟", "未计算字错率，也不填写开题报告字幕质量目标值"],
    }
    report_path = args.output_root / "asr_noisy_smoke_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "segment_count": len(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

