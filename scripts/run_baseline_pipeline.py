"""运行六段合成视频的工程基线。

结果用于检查工具链和缓存，不填写论文指标，也不替代真实标注数据实验。
"""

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


RAW = ROOT / "data" / "baseline" / "raw"
OUT = ROOT / "data" / "baseline" / "results"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: list[dict] = []
    for source in sorted(RAW.glob("*.mp4")):
        started = time.perf_counter()
        stem = source.stem
        target_dir = OUT / stem
        target_dir.mkdir(parents=True, exist_ok=True)
        normalized = target_dir / "normalized.mp4"
        normalize_video(source, normalized)
        metadata = probe_media(normalized)
        transnet = detect_transnet(normalized)
        pyscene = detect_pyscenedetect(normalized)
        video_stream = next(item for item in metadata.get("streams", []) if item.get("codec_type") == "video")
        fps_num, fps_den = (int(part) for part in video_stream.get("r_frame_rate", "25/1").split("/"))
        fps = fps_num / fps_den
        total_frames = int(round(float(metadata["format"]["duration"]) * fps))
        boundaries = merge_boundaries(transnet, pyscene)
        shots = build_shots(boundaries, total_frames, fps)
        extract_representative_frames(normalized, shots, target_dir / "frames")
        shots_path = save_shots(shots, target_dir / "shots.json")
        frame_paths = [shot.representative_frame for shot in shots if shot.representative_frame]
        index_path = build_faiss_index(frame_paths, target_dir / "frames.faiss") if frame_paths else None
        report.append(
            {
                "source": str(source),
                "normalized": str(normalized),
                "shot_count": len(shots),
                "transnet_count": len(transnet),
                "pyscenedetect_count": len(pyscene),
                "boundaries": boundaries,
                "has_audio": any(item.get("codec_type") == "audio" for item in metadata.get("streams", [])),
                "index": str(index_path) if index_path else None,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "asr": "skipped_no_audio" if not any(item.get("codec_type") == "audio" for item in metadata.get("streams", [])) else "blocked_ct2_native_inference",
            }
        )
    report_path = OUT / "baseline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

