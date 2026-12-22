"""在 6 段真实开发集上评测 CLIP 原始排序和融合重排。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.index_pipeline import build_clip_indices
from backend.app.services.search_pipeline import search_project
from backend.app.services.content_selection import confident
from backend.app.services.studio_plan import SCENES


def load_project(manifest_path: Path, index_root: Path, provider, descriptions=None) -> Project:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = []
    for item in manifest["samples"]:
        shots_path = Path(item["shots_path"])
        shots_data = json.loads(shots_path.read_text(encoding="utf-8"))
        sample_dir = shots_path.parent
        shots = []
        frames = []
        texts = []
        for row in shots_data:
            frame = sample_dir / "frames" / f"{row['shot_id']}.jpg"
            shot = Shot(
                row["shot_id"],
                row["start_seconds"],
                row["end_seconds"],
                description=(descriptions or {}).get(f"{item['id']}/{row['shot_id']}", row.get("description")),
                transcript=row.get("transcript"),
                representative_frame=str(frame),
                metadata=row.get("metadata", {}),
            )
            shots.append(shot)
            frames.append(frame)
            texts.append(" ".join(item for item in [shot.description, shot.transcript] if item))
        index_result = build_clip_indices(frames, texts, index_root / item["id"], provider, [shot.shot_id for shot in shots])
        videos.append(
            Video(
                video_id=item["id"],
                source_path=item["normalized"],
                shots=shots,
                metadata={
                    "video_type": item["category"],
                    "clip_image_index_path": index_result["image_index_path"],
                    "clip_text_index_path": index_result["text_index_path"],
                    "clip_index_metadata_path": index_result["metadata_path"],
                },
            )
        )
    return Project("retrieval-corpus-eval", "6 段检索开发集", videos=videos)


def key(row: dict) -> str:
    return f"{row['video_id']}/{row['shot_id']}"


def measure(rows: list[dict], relevant: set[str]) -> dict:
    ranked = [key(row) for row in rows]
    positions = [index + 1 for index, value in enumerate(ranked) if value in relevant]
    return {
        "top1": bool(positions and positions[0] == 1),
        "top5": bool(positions and positions[0] <= 5),
        "reciprocal_rank": 1 / positions[0] if positions else 0.0,
        "first_relevant_rank": positions[0] if positions else None,
    }


def summarize(rows: list[dict], key_name: str) -> dict:
    return {
        "top1": sum(item[key_name]["top1"] for item in rows) / len(rows),
        "top5": sum(item[key_name]["top5"] for item in rows) / len(rows),
        "mrr": sum(item[key_name]["reciprocal_rank"] for item in rows) / len(rows),
    }


def load_annotations(path: Path, valid_keys: set[str]) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("data_role") != "engineering_development_sample":
        raise ValueError("查询标注必须明确为工程开发样本")
    annotations = payload.get("queries")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("查询标注不能为空")
    ids = set()
    for item in annotations:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"].strip() or not isinstance(item.get("query"), str)
                or not item["query"].strip() or not isinstance(item.get("relevant"), list)
                or not item["relevant"] or not all(isinstance(k, str) for k in item["relevant"])):
            raise ValueError(f"查询标注无效：{item}")
        relevant = set(item["relevant"])
        if item["id"] in ids or len(relevant) != len(item["relevant"]):
            raise ValueError("查询编号或相关镜头重复")
        ids.add(item["id"])
        if payload.get("descriptions") and len(valid_keys - relevant) < 5:
            raise ValueError("该查询必然命中前五，无法检验排序")
        if relevant - valid_keys:
            raise ValueError(f"查询标注无效：{item}")
    return annotations


def main() -> int:
    parser = argparse.ArgumentParser(description="评测 CLIP 原始排序与融合重排")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/real_samples/retrieval_corpus/manifest.json",
        help="检索语料 manifest，默认使用 6 段开发集",
    )
    parser.add_argument(
        "--annotation-file",
        type=Path,
        default=ROOT / "data/real_samples/retrieval_corpus/query_annotations.json",
        help="人工查询标注 JSON，可替换为改写查询集",
    )
    parser.add_argument(
        "--index-root",
        type=Path,
        default=ROOT / "data/cache/retrieval_corpus_clip",
        help="CLIP 索引缓存目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/cache/retrieval_corpus_clip/retrieval_corpus_comparison.json",
        help="评测报告输出路径",
    )
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    annotation_path = args.annotation_file.resolve()
    index_root = args.index_root.resolve()
    output_path = args.output.resolve()
    provider = build_clip_provider()
    labels = json.loads(annotation_path.read_text(encoding="utf-8"))
    project = load_project(manifest_path, index_root, provider, labels.get("descriptions"))
    valid_keys = {f"{video.video_id}/{shot.shot_id}" for video in project.videos for shot in video.shots}
    if "descriptions" in labels and set(labels["descriptions"]) != valid_keys:
        raise ValueError("代拟描述与镜头集合不一致")
    annotations = load_annotations(annotation_path, valid_keys)
    rows = []
    for annotation in annotations:
        result = search_project(project, annotation["query"], top_k=100, embedding_provider=provider)
        original = sorted(result["results"], key=lambda item: (-item["clip_score"], item["video_id"], item["shot_id"]))
        optimized = result["results"]
        accepted = next((key(r) for r in optimized if confident(r, annotation["query"], SCENES)), None)
        rows.append(
            {
                "annotation_id": annotation["id"],
                "query": annotation["query"],
                "split": annotation.get("split", "unspecified"),
                "relevant": sorted(annotation["relevant"]),
                "original": measure(original, set(annotation["relevant"])),
                "optimized": measure(optimized, set(annotation["relevant"])),
                "auto_selection": accepted,
                "auto_result": ("rejected" if not accepted else
                                "hit" if accepted in annotation["relevant"] else "wrong"),
                "original_top5": [key(item) for item in original[:5]],
                "optimized_top5": [key(item) for item in optimized[:5]],
            }
        )
    summary = {
        "sample_count": len(project.videos),
        "shot_count": sum(len(video.shots) for video in project.videos),
        "query_count": len(rows),
        "annotation_file": str(annotation_path.relative_to(ROOT)),
        "results": rows,
        "auto_selection": {k: sum(r["auto_result"] == k for r in rows)
                           for k in ("hit", "wrong", "rejected")},
        "original": summarize(rows, "original"),
        "optimized": summarize(rows, "optimized"),
        "by_split": {
            split: {
                "query_count": len(items),
                "original": summarize(items, "original"),
                "optimized": summarize(items, "optimized"),
            }
            for split in sorted({item["split"] for item in rows})
            for items in [[row for row in rows if row["split"] == split]]
        },
        "evaluation_role": "engineering_development_sample",
        "annotation_status": labels.get("annotation_status", "legacy"),
        "guaranteed_top5": [q["id"] for q in annotations if len(valid_keys - set(q["relevant"])) < 5],
    }
    output = output_path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
