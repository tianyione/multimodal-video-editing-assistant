"""构建 6 段真实开发素材的镜头级检索开发集。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.media_tools import probe_media
from backend.app.services.shot_pipeline import (
    build_shots,
    detect_pyscenedetect,
    detect_transnet,
    extract_representative_frames,
    merge_boundaries,
    normalize_video,
    save_shots,
)


CORPUS = [
    {
        "id": "mixkit_interview_job_6052",
        "category": "interview",
        "source": "data/real_samples/mixkit/mixkit_interview_job_6052.mp4",
        "description": "室内求职面试，男子手持文件，桌旁有郁金香",
    },
    {
        "id": "mixkit_interview_office_5660",
        "category": "interview",
        "source": "data/real_samples/mixkit/mixkit_interview_office_5660.mp4",
        "description": "办公室面试，女性记录，面对男性候选人",
    },
    {
        "id": "mixkit_waterfall_forest_2213",
        "category": "scenery",
        "source": "data/real_samples/mixkit/mixkit_waterfall_forest_2213.mp4",
        "description": "森林瀑布落在岩石上，周围是绿色植被",
    },
    {
        "id": "mixkit_sunset_beach_2168",
        "category": "scenery",
        "source": "data/real_samples/mixkit/mixkit_sunset_beach_2168.mp4",
        "description": "海边橙色日落，海面与棕榈树形成剪影",
    },
    {
        "id": "wikimedia_wikipedia20_darya_avner",
        "category": "interview",
        "source": "data/real_samples/stage1_results/audio_samples/wikimedia_wikipedia20_darya_avner/normalized.mp4",
        "description": "多人室内访谈对话，带英语语音",
    },
    {
        "id": "wikimedia_wp25post1",
        "category": "interview",
        "source": "data/real_samples/stage1_results/audio_samples/wikimedia_wp25post1/normalized.mp4",
        "description": "多人室内采访对话，带英语语音",
    },
]


def process_item(item: dict, output_root: Path) -> dict:
    started = time.perf_counter()
    source = ROOT / item["source"]
    target = output_root / "results" / item["id"]
    target.mkdir(parents=True, exist_ok=True)
    normalized = target / "normalized.mp4"
    # 已归一化的 Wikimedia 样本仍复制到独立结果目录，保证本次数据集产物自洽。
    normalize_video(source, normalized)
    metadata = probe_media(normalized)
    stream = next(item for item in metadata["streams"] if item.get("codec_type") == "video")
    numerator, denominator = (int(part) for part in stream.get("r_frame_rate", "25/1").split("/"))
    fps = numerator / denominator if denominator else 25.0
    duration = float(metadata["format"].get("duration", 0))
    total_frames = max(1, int(round(duration * fps)))
    transnet = detect_transnet(normalized)
    pyscene = detect_pyscenedetect(normalized)
    shots = build_shots(merge_boundaries(transnet, pyscene), total_frames, fps)
    extract_representative_frames(normalized, shots, target / "frames")
    for shot in shots:
        shot.description = item["description"]
        shot.metadata.update({"description_source": "manual_review", "description_confidence": "development_annotation"})
    shots_path = save_shots(shots, target / "shots.json")
    return {
        "id": item["id"],
        "category": item["category"],
        "source": item["source"],
        "description": item["description"],
        "duration_seconds": round(duration, 3),
        "resolution": f"{stream.get('width')}x{stream.get('height')}",
        "fps": round(fps, 3),
        "has_audio": any(value.get("codec_type") == "audio" for value in metadata["streams"]),
        "transnet_count": len(transnet),
        "pyscenedetect_count": len(pyscene),
        "shot_count": len(shots),
        "shots": [
            {"shot_id": shot.shot_id, "start_seconds": shot.start_seconds, "end_seconds": shot.end_seconds}
            for shot in shots
        ],
        "normalized": str(normalized),
        "shots_path": str(shots_path),
        "frames_dir": str(target / "frames"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> int:
    output_root = ROOT / "data/real_samples/retrieval_corpus"
    report = {
        "schema_version": "retrieval-corpus-0.1",
        "data_role": "engineering_development_sample",
        "sample_count": len(CORPUS),
        "samples": [process_item(item, output_root) for item in CORPUS],
    }
    report_path = output_root / "manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"sample_count": len(report["samples"]), "shot_count": sum(item["shot_count"] for item in report["samples"]), "manifest": str(report_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

