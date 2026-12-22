"""使用两个新项目串行处理同一文件，核对耗时与原始产物。"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.artifact_contracts import sha256_file
from backend.app.services.project_pipeline import new_project, new_video, process_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1", VIDEO_ASSISTANT_ENABLE_CLIP="1",
        VIDEO_ASSISTANT_CLIP_OFFLINE="1", VIDEO_ASSISTANT_CLIP_DEVICE="cpu",
        VIDEO_ASSISTANT_CLIP_CHECKPOINT=str(ROOT / "models/clip/ViT-B-32.pt"),
        VIDEO_ASSISTANT_ASR_MODEL=str(ROOT / "models/faster-whisper-small"),
        VIDEO_ASSISTANT_RUN_ISOLATED_ASR="1", VIDEO_ASSISTANT_REUSE="0" if args.no_reuse else "1",
    )
    root = ROOT / "data/cache/reuse_checks" / uuid4().hex[:12]
    runs = []
    for label in ("first", "repeat"):
        project = new_project(label)
        video = new_video(str(args.source))
        video.metadata["speech"] = "zh"
        project.videos.append(video)
        start = time.perf_counter()
        result = process_video(project, video, root)
        elapsed = round(time.perf_counter() - start, 3)
        if result["clip_status"] != "success" or result["asr_status"] != "success_isolated_environment":
            raise RuntimeError(result)
        folder = Path(video.source_path).parent
        files = ["normalized.mp4", "shot_detection.json", "asr/transcript.json", "asr/subtitle.srt",
                 "clip_image.faiss", "clip_text.faiss"] + sorted(p.relative_to(folder).as_posix()
                                                               for p in (folder / "frames").glob("*.jpg"))
        hashes = {name: sha256_file(folder / name) for name in files}
        runs.append(dict(label=label, seconds=elapsed, hits=result["cache_hits"], hashes=hashes))
        print(label, elapsed, result["cache_hits"], flush=True)
    report = root / "comparison.json"
    report.write_text(json.dumps(runs, indent=2), encoding="utf8")
    print(report)
    if runs[0]["hashes"] != runs[1]["hashes"]:
        raise RuntimeError("两次产物有差异，请核对 comparison.json")
    if not args.no_reuse and len(runs[1]["hits"]) != 5:
        raise RuntimeError("重复处理未命中全部五个阶段")


if __name__ == "__main__":
    main()
