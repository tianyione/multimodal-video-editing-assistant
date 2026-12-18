"""处理网络获取的公开许可示例视频。

结果只用于工程开发，不计入论文 100 段测试集。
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
from backend.app.services.visual_describer import build_visual_describer


def main() -> int:
    manifest_path = ROOT / "data" / "real_samples" / "mixkit" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_root = ROOT / "data" / "real_samples" / "results"
    output_root.mkdir(parents=True, exist_ok=True)
    describer = build_visual_describer()
    report: list[dict] = []
    for item in manifest["items"]:
        started = time.perf_counter()
        source = ROOT / item["local_path"]
        target_dir = output_root / item["id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        normalized = target_dir / "normalized.mp4"
        normalize_video(source, normalized)
        metadata = probe_media(normalized)
        video_stream = next(item for item in metadata.get("streams", []) if item.get("codec_type") == "video")
        fps_num, fps_den = (int(part) for part in video_stream.get("r_frame_rate", "25/1").split("/"))
        fps = fps_num / fps_den
        total_frames = int(round(float(metadata["format"]["duration"]) * fps))
        transnet = detect_transnet(normalized)
        pyscene = detect_pyscenedetect(normalized)
        boundaries = merge_boundaries(transnet, pyscene)
        shots = build_shots(boundaries, total_frames, fps)
        extract_representative_frames(normalized, shots, target_dir / "frames")
        save_shots(shots, target_dir / "shots.json")
        frame_paths = [shot.representative_frame for shot in shots if shot.representative_frame]
        descriptions = describer.describe(frame_paths) if frame_paths else []
        for shot, description in zip([shot for shot in shots if shot.representative_frame], descriptions):
            shot.description = description.text
            shot.metadata["visual_provider"] = description.provider
            shot.metadata["visual_confidence"] = description.confidence
        save_shots(shots, target_dir / "shots.json")
        index_path = build_faiss_index(frame_paths, target_dir / "frames.faiss") if frame_paths else None
        report.append(
            {
                "id": item["id"],
                "source": str(source),
                "source_page": item["page_url"],
                "license": item["license_url"],
                "duration_seconds": float(metadata["format"]["duration"]),
                "resolution": f"{video_stream.get('width')}x{video_stream.get('height')}",
                "transnet_count": len(transnet),
                "pyscenedetect_count": len(pyscene),
                "shot_count": len(shots),
                "visual_provider": describer.provider,
                "index": str(index_path) if index_path else None,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        )
    report_path = output_root / "web_sample_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
