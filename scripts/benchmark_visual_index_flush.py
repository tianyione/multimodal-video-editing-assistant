"""使用真实长视频和本地 CLIP 向量比较视觉索引刷新间隔。

该脚本只评估索引追加与磁盘发布，不运行镜头检测、字幕和画面描述。它从
同一段真实长视频按时间间隔抽取代表帧，编码一次图像和文本向量，再分别
以刷新间隔 1 与 3 写入索引。这样可以隔离磁盘写放大，避免把感知流水线
耗时混入本轮对比。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.artifact_contracts import sha256_file
from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.index_pipeline import IncrementalFaissIndex, image_batches
from backend.app.services.media_tools import probe_media, run_ffmpeg


def extract_frames(video: Path, frame_dir: Path, interval_seconds: float) -> list[Path]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frame_dir.glob("frame_*.jpg"))
    manifest = frame_dir / "frame_manifest.json"
    expected = {"source_sha256": sha256_file(video), "interval_seconds": interval_seconds}
    if existing and manifest.is_file():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")) == expected:
                return existing
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    for frame in existing:
        frame.unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)
    run_ffmpeg([
        "-y", "-i", str(video), "-an",
        "-vf", f"fps=1/{interval_seconds},scale=640:-2",
        "-q:v", "3", str(frame_dir / "frame_%06d.jpg"),
    ])
    frames = sorted(frame_dir.glob("frame_*.jpg"))
    manifest.write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return frames


def benchmark_interval(image_vectors: np.ndarray, text_vectors: np.ndarray, output_dir: Path,
                       interval: int, block_size: int) -> dict:
    run_dir = output_dir / f"flush_{interval}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    image_index = IncrementalFaissIndex()
    text_index = IncrementalFaissIndex()
    write_calls = 0
    written_bytes = 0
    flushes = 0
    started = time.perf_counter()
    block_count = 0
    for start in range(0, len(image_vectors), block_size):
        block_count += 1
        image_index.add(image_vectors[start : start + block_size])
        text_index.add(text_vectors[start : start + block_size])
        should_flush = block_count % interval == 0
        if should_flush:
            image_path = image_index.write(run_dir / "clip_image.faiss")
            text_path = text_index.write(run_dir / "clip_text.faiss")
            write_calls += 2
            written_bytes += image_path.stat().st_size + text_path.stat().st_size
            flushes += 1
    if block_count and block_count % interval:
        image_path = image_index.write(run_dir / "clip_image.faiss")
        text_path = text_index.write(run_dir / "clip_text.faiss")
        write_calls += 2
        written_bytes += image_path.stat().st_size + text_path.stat().st_size
        flushes += 1
    elapsed = time.perf_counter() - started
    return {
        "flush_interval_blocks": interval,
        "block_size": block_size,
        "block_count": block_count,
        "flush_count": flushes,
        "write_calls": write_calls,
        "written_bytes": written_bytes,
        "elapsed_seconds": round(elapsed, 3),
        "final_item_count": image_index.ntotal,
        "image_index_bytes": (run_dir / "clip_image.faiss").stat().st_size,
        "text_index_bytes": (run_dir / "clip_text.faiss").stat().st_size,
        "output_dir": str(run_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/cache/visual_index_flush_benchmark")
    parser.add_argument("--sample-interval", type=float, default=30.0)
    parser.add_argument("--block-size", type=int, default=5)
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        print(f"❌ 视频不存在：{video}", file=sys.stderr)
        return 2
    if args.sample_interval <= 0 or args.block_size <= 0:
        print("❌ sample-interval 和 block-size 必须大于 0", file=sys.stderr)
        return 2
    try:
        probe = probe_media(video)
        duration = float((probe.get("format") or {}).get("duration") or 0)
        if duration < 600:
            print(f"❌ 输入视频只有 {duration:.3f} 秒，至少需要 600 秒长视频", file=sys.stderr)
            return 2
        output = args.output.resolve()
        frames = extract_frames(video, output / "frames", args.sample_interval)
        if len(frames) < 4:
            print("❌ 抽取代表帧数量不足，无法比较刷新间隔", file=sys.stderr)
            return 2
        provider = build_clip_provider()
        embedding_started = time.perf_counter()
        image_vectors = image_batches(provider, frames)
        texts = [f"long video frame {index + 1} at approximately {index * args.sample_interval:.1f} seconds"
                 for index in range(len(frames))]
        text_vectors = provider.encode_texts(texts)
        embedding_elapsed = time.perf_counter() - embedding_started
        if image_vectors.shape != text_vectors.shape:
            raise ValueError(f"图像和文字向量形状不一致：{image_vectors.shape} / {text_vectors.shape}")
        results = [
            benchmark_interval(image_vectors, text_vectors, output, 1, args.block_size),
            benchmark_interval(image_vectors, text_vectors, output, 3, args.block_size),
        ]
        report = {
            "report_schema": "visual-index-flush-benchmark-1.0",
            "data_role": "engineering_long_video_benchmark",
            "source_video": str(video),
            "source_sha256": sha256_file(video),
            "duration_seconds": duration,
            "sample_interval_seconds": args.sample_interval,
            "frame_count": len(frames),
            "provider": provider.metadata,
            "embedding_elapsed_seconds": round(embedding_elapsed, 3),
            "results": results,
            "notes": [
                "同一输入和同一批 CLIP 向量分别测试刷新间隔 1 与 3",
                "本报告只测索引追加和磁盘发布，不代表完整感知流水线吞吐",
                "该视频属于本机工程缓存，不属于论文正式验证集",
            ],
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"❌ 刷新间隔对比失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
