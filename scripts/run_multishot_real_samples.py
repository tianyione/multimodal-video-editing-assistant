"""用公开许可真实片段构建多镜头开发样本并运行感知流水线。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.index_pipeline import build_faiss_index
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
from backend.app.services.visual_describer import build_visual_describer


SAMPLES = {
    "multishot_interviews": [
        "data/real_samples/mixkit/mixkit_interview_job_6052.mp4",
        "data/real_samples/mixkit/mixkit_interview_office_5660.mp4",
    ],
    "multishot_scenery": [
        "data/real_samples/mixkit/mixkit_waterfall_forest_2213.mp4",
        "data/real_samples/mixkit/mixkit_sunset_beach_2168.mp4",
    ],
    "multishot_mixed": [
        "data/real_samples/mixkit/mixkit_interview_job_6052.mp4",
        "data/real_samples/mixkit/mixkit_waterfall_forest_2213.mp4",
        "data/real_samples/mixkit/mixkit_sunset_beach_2168.mp4",
    ],
}


def concat_sources(sources: list[Path], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    concat_file = target.with_suffix(".txt")
    concat_file.write_text("".join(f"file '{path.as_posix()}'\n" for path in sources), encoding="utf-8")
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(target)],
        check=True,
        capture_output=True,
        text=True,
    )


def process_sample(sample_id: str, sources: list[Path], output_root: Path, describer) -> dict:
    started = time.perf_counter()
    source_dir = output_root / "sources"
    source = source_dir / f"{sample_id}.mp4"
    concat_sources(sources, source)
    target_dir = output_root / "results" / sample_id
    target_dir.mkdir(parents=True, exist_ok=True)
    normalized = target_dir / "normalized.mp4"
    normalize_video(source, normalized)
    metadata = probe_media(normalized)
    video_stream = next(item for item in metadata["streams"] if item.get("codec_type") == "video")
    fps_num, fps_den = (int(part) for part in video_stream.get("r_frame_rate", "25/1").split("/"))
    fps = fps_num / fps_den
    total_frames = int(round(float(metadata["format"]["duration"]) * fps))
    transnet = detect_transnet(normalized)
    pyscene = detect_pyscenedetect(normalized)
    shots = build_shots(merge_boundaries(transnet, pyscene), total_frames, fps)
    extract_representative_frames(normalized, shots, target_dir / "frames")
    frame_paths = [shot.representative_frame for shot in shots if shot.representative_frame]
    descriptions = describer.describe(frame_paths) if frame_paths else []
    for shot, description in zip([shot for shot in shots if shot.representative_frame], descriptions):
        shot.description = description.text
        shot.metadata["visual_provider"] = description.provider
        shot.metadata["visual_confidence"] = description.confidence
    save_shots(shots, target_dir / "shots.json")
    index_path = build_faiss_index(frame_paths, target_dir / "frames.faiss") if frame_paths else None
    return {
        "id": sample_id,
        "sources": [str(path) for path in sources],
        "source": str(source),
        "duration_seconds": float(metadata["format"]["duration"]),
        "resolution": f"{video_stream.get('width')}x{video_stream.get('height')}",
        "transnet_count": len(transnet),
        "pyscenedetect_count": len(pyscene),
        "shot_count": len(shots),
        "shots": [
            {"shot_id": shot.shot_id, "start_seconds": shot.start_seconds, "end_seconds": shot.end_seconds, "description": shot.description}
            for shot in shots
        ],
        "visual_provider": describer.provider,
        "index": str(index_path) if index_path else None,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> int:
    output_root = ROOT / "data/real_samples/multishot"
    describer = build_visual_describer()
    report = [
        process_sample(sample_id, [ROOT / source for source in sources], output_root, describer)
        for sample_id, sources in SAMPLES.items()
    ]
    manifest = {"data_role": "engineering_development_sample", "samples": report}
    (output_root / "multishot_real_sample_report.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

