"""真实多查询检索与 FAISS 进程内缓存对比。

该脚本复用项目已经落盘的镜头、FAISS 图像/文本索引和 CLIP 查询编码链路。
它只用于工程缓存验收，不计算论文 Top-5 命中率。对比模式如下：

* cold_each_query：每个查询前清空索引缓存，模拟每次重新读盘。
* process_cache：整批查询只清空一次，复用进程内索引对象。

CLIP 模型在两种模式前统一预热，避免把模型首次加载时间混入索引缓存结论。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from statistics import mean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.domain.models import Project, Shot, Video
from backend.app.services import search_pipeline
from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.search_pipeline import search_project


DEFAULT_PROJECT = Path("data/cache/demand/processed/1a4e7f0ba982/d92da07c29ce")
DEFAULT_QUERIES = ["人物", "采访", "室内", "蓝色画面", "风景", "城市", "讲话", "特写"]


def load_project(folder: Path) -> Project:
    metadata = json.loads((folder / "clip_index_metadata.json").read_text(encoding="utf-8"))
    raw_shots = json.loads((folder / "shots.json").read_text(encoding="utf-8"))
    shots = [Shot(**{key: value for key, value in row.items() if key in Shot.__dataclass_fields__}) for row in raw_shots]
    source = folder / "normalized.mp4"
    video = Video(
        video_id="real_cache_benchmark_video",
        source_path=str(source),
        duration_seconds=max((shot.end_seconds for shot in shots), default=0.0),
        shots=shots,
        metadata={
            "video_type": "oral",
            "clip_index_metadata_path": str(folder / "clip_index_metadata.json"),
            "clip_image_index_path": str(folder / metadata["image_index"]),
            "clip_text_index_path": str(folder / metadata["text_index"]),
        },
    )
    return Project(project_id="real_cache_benchmark", name="真实索引缓存验收", videos=[video])


class RssSampler:
    def __init__(self, interval: float = 0.01) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self.samples: list[int] = []
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "RssSampler":
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("真实内存对比需要 psutil") from exc
        process = psutil.Process(os.getpid())

        def sample() -> None:
            while not self._stop.is_set():
                try:
                    self.samples.append(process.memory_info().rss)
                except Exception:
                    pass
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


def rss_bytes() -> int:
    import psutil

    return int(psutil.Process(os.getpid()).memory_info().rss)


def run_mode(
    project: Project,
    provider: Any,
    queries: list[str],
    mode: str,
    load_counter: Callable[[], int],
) -> dict[str, Any]:
    search_pipeline.clear_clip_index_cache()
    before = rss_bytes()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with RssSampler() as sampler:
        for query in queries:
            if mode == "cold_each_query":
                search_pipeline.clear_clip_index_cache()
            query_started = time.perf_counter()
            result = search_project(project, query, top_k=5, embedding_provider=provider)
            rows.append(
                {
                    "query": query,
                    "strategy": result["strategy"],
                    "result_ids": [f"{row['video_id']}/{row['shot_id']}" for row in result["results"]],
                    "result_count": len(result["results"]),
                    "elapsed_ms": round((time.perf_counter() - query_started) * 1000, 3),
                }
            )
    elapsed_ms = (time.perf_counter() - started) * 1000
    after = rss_bytes()
    peak = max(sampler.samples or [before, after])
    return {
        "mode": mode,
        "query_count": len(queries),
        "batch_elapsed_ms": round(elapsed_ms, 3),
        "mean_query_ms": round(mean(row["elapsed_ms"] for row in rows), 3) if rows else 0.0,
        "rss_before_mib": round(before / 1024 / 1024, 3),
        "rss_after_mib": round(after / 1024 / 1024, 3),
        "rss_peak_mib": round(peak / 1024 / 1024, 3),
        "rss_delta_mib": round((after - before) / 1024 / 1024, 3),
        "index_load_calls": load_counter(),
        "queries": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="真实多查询 FAISS 进程内缓存验收")
    parser.add_argument("--project-folder", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path, default=Path("data/cache/search_index_cache_benchmark_20261226.json"))
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    args = parser.parse_args()
    folder = args.project_folder.resolve()
    project = load_project(folder)

    provider = build_clip_provider()
    # 预热本地 CLIP，比较范围保持在索引读盘和查询阶段。
    provider.encode_texts(["缓存预热"])

    original_loader = search_pipeline.load_faiss_index
    load_calls = {"value": 0}

    def counted_loader(path):
        load_calls["value"] += 1
        return original_loader(path)

    search_pipeline.load_faiss_index = counted_loader
    try:
        load_calls["value"] = 0
        cold = run_mode(project, provider, args.queries, "cold_each_query", lambda: load_calls["value"])
        cold_calls = load_calls["value"]
        load_calls["value"] = 0
        cached = run_mode(project, provider, args.queries, "process_cache", lambda: load_calls["value"])
        cached_calls = load_calls["value"]
    finally:
        search_pipeline.load_faiss_index = original_loader

    cold_ids = [row["result_ids"] for row in cold["queries"]]
    cached_ids = [row["result_ids"] for row in cached["queries"]]
    report = {
        "schema_version": "search-index-cache-benchmark-0.1",
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "project_folder": str(folder),
        "index_item_count": len(project.videos[0].shots),
        "provider": provider.metadata,
        "queries": args.queries,
        "result_order_identical": cold_ids == cached_ids,
        "cold_each_query": {**cold, "index_load_calls": cold_calls},
        "process_cache": {**cached, "index_load_calls": cached_calls},
        "interpretation": {
            "scope": "工程缓存验收，不是论文检索准确率实验",
            "query_result_consistency": "通过" if cold_ids == cached_ids else "失败",
            "cache_load_reduction": f"{cold_calls} -> {cached_calls}",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "result_order_identical": report["result_order_identical"],
        "cold_index_load_calls": cold_calls,
        "cached_index_load_calls": cached_calls,
        "cold_batch_ms": cold["batch_elapsed_ms"],
        "cached_batch_ms": cached["batch_elapsed_ms"],
        "cold_peak_mib": cold["rss_peak_mib"],
        "cached_peak_mib": cached["rss_peak_mib"],
    }, ensure_ascii=False))
    return 0 if report["result_order_identical"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
