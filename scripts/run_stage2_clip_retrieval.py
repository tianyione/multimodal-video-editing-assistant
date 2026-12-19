"""阶段二 CLIP + FAISS + 自适应检索小样本入口。

该脚本读取阶段一已经生成的代表帧和镜头 JSON，把图像向量、镜头文本向量
分别写入临时索引，再用同一个 CLIP 文本编码器执行融合检索。索引默认写入
data/cache，避免把模型缓存和二进制索引提交到公共仓库。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.index_pipeline import build_clip_indices
from backend.app.services.search_pipeline import search_project


def load_stage1_project() -> Project:
    manifest = json.loads((ROOT / "data/real_samples/stage1_manifest.json").read_text(encoding="utf-8"))
    review_path = ROOT / "data/real_samples/results/assistant_visual_review.json"
    review_rows = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else []
    review_by_id = {row["id"]: row["description"] for row in review_rows}
    videos = []
    for item in manifest["items"]:
        shots_path = ROOT / "data/real_samples/stage1_results" / item["id"] / "shots.json"
        raw_shots = json.loads(shots_path.read_text(encoding="utf-8"))
        shots = [Shot(**{key: value for key, value in row.items() if key in Shot.__dataclass_fields__}) for row in raw_shots]
        if item["id"] in review_by_id and shots:
            shots[0].description = review_by_id[item["id"]]
        videos.append(
            Video(
                video_id=item["id"],
                source_path=item["source_path"],
                metadata={
                    "video_type": item["category"],
                    "description_source": "assistant_review" if item["id"] in review_by_id else "stage1_result",
                },
                shots=shots,
            )
        )
    return Project(project_id="stage2-real-samples", name="阶段二 CLIP 小样本", videos=videos)


def run(output_root: Path) -> dict:
    started = time.perf_counter()
    provider = build_clip_provider()
    project = load_stage1_project()
    reports = []
    for video in project.videos:
        frame_shots = [shot for shot in video.shots if shot.representative_frame]
        frame_paths = [ROOT / str(shot.representative_frame).replace("\\", "/") for shot in frame_shots]
        result = build_clip_indices(
            frame_paths,
            [" ".join(item for item in [shot.description, shot.transcript] if item) for shot in frame_shots],
            output_root / video.video_id,
            provider,
            record_ids=[shot.shot_id for shot in frame_shots],
        )
        video.metadata.update(
            {
                "clip_image_index_path": result["image_index_path"],
                "clip_text_index_path": result["text_index_path"],
                "clip_index_metadata_path": result["metadata_path"],
            }
        )
        reports.append(
            {
                "video_id": video.video_id,
                "video_type": video.metadata["video_type"],
                "shot_count": len(frame_shots),
                "metadata": result["metadata"],
            }
        )
    queries = ["红色画面", "蓝色办公室", "森林瀑布", "海边日落"]
    search_reports = [search_project(project, query, embedding_provider=provider) for query in queries]
    return {
        "schema_version": "stage2-clip-0.1",
        "data_role": "engineering_development_sample",
        "provider": provider.metadata,
        "sample_count": len(reports),
        "reports": reports,
        "queries": search_reports,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "target_evaluation_status": "not_evaluated",
        "note": "当前报告用于 CLIP 调用、索引落盘和融合检索工程验证，不填写论文 Top-5 指标。",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data/cache/stage2_clip",
        help="CLIP 索引和报告输出目录，默认位于被 gitignore 排除的缓存目录",
    )
    args = parser.parse_args()
    report = run(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    report_path = args.output_root / "stage2_clip_retrieval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)
    print(json.dumps({"sample_count": report["sample_count"], "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


