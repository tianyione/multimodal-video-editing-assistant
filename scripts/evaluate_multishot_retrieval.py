"""在多镜头真实开发样本上比较 CLIP 原始排序和重排结果。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.index_pipeline import build_clip_indices
from backend.app.services.search_pipeline import search_project


DESCRIPTION_BY_SOURCE = {
    "mixkit_interview_job_6052": "室内求职面试，男子手持文件，桌旁有郁金香",
    "mixkit_interview_office_5660": "办公室面试，女性记录，面对男性候选人",
    "mixkit_waterfall_forest_2213": "森林瀑布落在岩石上，周围是绿色植被",
    "mixkit_sunset_beach_2168": "海边橙色日落，海面与棕榈树形成剪影",
}

ANNOTATIONS = [
    {"query": "求职面试", "relevant": {"multishot_interviews/shot_0001", "multishot_mixed/shot_0001"}},
    {"query": "办公室面试", "relevant": {"multishot_interviews/shot_0002"}},
    {"query": "森林瀑布", "relevant": {"multishot_scenery/shot_0001", "multishot_mixed/shot_0002"}},
    {"query": "海边日落", "relevant": {"multishot_scenery/shot_0002", "multishot_mixed/shot_0003"}},
]


def description_for(sample_id: str, shot_index: int) -> str:
    source_ids = {
        "multishot_interviews": ["mixkit_interview_job_6052", "mixkit_interview_office_5660"],
        "multishot_scenery": ["mixkit_waterfall_forest_2213", "mixkit_sunset_beach_2168"],
        "multishot_mixed": ["mixkit_interview_job_6052", "mixkit_waterfall_forest_2213", "mixkit_sunset_beach_2168"],
    }
    return DESCRIPTION_BY_SOURCE[source_ids[sample_id][shot_index]]


def load_project(output_root: Path, index_root: Path, provider) -> Project:
    report = json.loads((output_root / "multishot_real_sample_report.json").read_text(encoding="utf-8"))
    videos = []
    for item in report["samples"]:
        sample_dir = output_root / "results" / item["id"]
        shots = []
        frame_paths = []
        text_records = []
        for index, row in enumerate(item["shots"]):
            frame = sample_dir / "frames" / f"shot_{index + 1:04d}.jpg"
            description = description_for(item["id"], index)
            shots.append(Shot(row["shot_id"], row["start_seconds"], row["end_seconds"], description=description, representative_frame=str(frame)))
            frame_paths.append(frame)
            text_records.append(description)
        index_result = build_clip_indices(frame_paths, text_records, index_root / item["id"], provider, [shot.shot_id for shot in shots])
        videos.append(
            Video(
                video_id=item["id"],
                source_path=item["source"],
                shots=shots,
                metadata={
                    "video_type": "interview" if "interview" in item["id"] else "scenery",
                    "clip_image_index_path": index_result["image_index_path"],
                    "clip_text_index_path": index_result["text_index_path"],
                    "clip_index_metadata_path": index_result["metadata_path"],
                },
            )
        )
    return Project("multishot-eval", "多镜头检索评测", videos=videos)


def rank_key(row: dict) -> str:
    return f"{row['video_id']}/{row['shot_id']}"


def evaluate(rows: list[dict], relevant: set[str]) -> dict:
    ranked = [rank_key(row) for row in rows]
    positions = [index + 1 for index, key in enumerate(ranked) if key in relevant]
    return {
        "top1": bool(positions and positions[0] == 1),
        "top5": bool(positions and positions[0] <= 5),
        "reciprocal_rank": 1 / positions[0] if positions else 0.0,
        "first_relevant_rank": positions[0] if positions else None,
    }


def main() -> int:
    provider = build_clip_provider()
    output_root = ROOT / "data/real_samples/multishot"
    index_root = ROOT / "data/cache/multishot_clip"
    project = load_project(output_root, index_root, provider)
    results = []
    for annotation in ANNOTATIONS:
        result = search_project(project, annotation["query"], top_k=20, embedding_provider=provider)
        original = sorted(result["results"], key=lambda row: (-row["clip_score"], row["video_id"], row["shot_id"]))
        optimized = result["results"]
        results.append({
            "query": annotation["query"],
            "relevant": sorted(annotation["relevant"]),
            "original": evaluate(original, annotation["relevant"]),
            "optimized": evaluate(optimized, annotation["relevant"]),
            "original_top5": [rank_key(row) for row in original[:5]],
            "optimized_top5": [rank_key(row) for row in optimized[:5]],
        })
    summary = {
        "sample_count": len(project.videos),
        "shot_count": sum(len(video.shots) for video in project.videos),
        "query_count": len(results),
        "results": results,
        "original": {
            "top1": sum(row["original"]["top1"] for row in results) / len(results),
            "top5": sum(row["original"]["top5"] for row in results) / len(results),
            "mrr": sum(row["original"]["reciprocal_rank"] for row in results) / len(results),
        },
        "optimized": {
            "top1": sum(row["optimized"]["top1"] for row in results) / len(results),
            "top5": sum(row["optimized"]["top5"] for row in results) / len(results),
            "mrr": sum(row["optimized"]["reciprocal_rank"] for row in results) / len(results),
        },
        "evaluation_role": "engineering_development_sample",
    }
    path = ROOT / "data/cache/multishot_clip/multishot_retrieval_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

