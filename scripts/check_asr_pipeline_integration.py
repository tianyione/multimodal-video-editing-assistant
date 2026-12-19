"""验证项目处理流程在显式开启隔离 ASR 后能写回字幕和镜头文本。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.project_pipeline import new_project, new_video, process_video


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="data/real_samples/stage1_results/audio_samples/wikimedia_wp25post1/normalized.mp4",
    )
    parser.add_argument("--output-root", default="data/cache/asr_pipeline_integration")
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    source = (ROOT / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
    output_root = (ROOT / args.output_root).resolve() if not Path(args.output_root).is_absolute() else Path(args.output_root)
    os.environ["VIDEO_ASSISTANT_RUN_ISOLATED_ASR"] = "1"
    os.environ["VIDEO_ASSISTANT_ASR_MODEL"] = args.model
    os.environ["VIDEO_ASSISTANT_ASR_LANGUAGE"] = args.language or ""
    os.environ["VIDEO_ASSISTANT_ENABLE_CLIP"] = "0"

    project = new_project("ASR integration check")
    video = new_video(str(source))
    project.videos.append(video)
    result = process_video(project, video, output_root)
    report = {
        "data_role": "engineering_integration_check",
        "source": str(source),
        "status": result["status"],
        "asr_status": result["asr_status"],
        "asr_error": result["asr_error"],
        "shot_count": result["shot_count"],
        "subtitle_count": result["subtitle_count"],
        "preflight_valid": result["preflight_valid"],
        "subtitle_texts": [subtitle.text for subtitle in video.subtitles],
        "shot_transcripts": [shot.transcript for shot in video.shots],
        "artifact_manifest": result["artifact_manifest"],
        "preflight_report": result["preflight_report"],
        "target_evaluation_status": "not_evaluated",
    }
    report_path = output_root / "integration_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "success" and report["asr_status"] == "success_isolated_environment" else 1


if __name__ == "__main__":
    raise SystemExit(main())

