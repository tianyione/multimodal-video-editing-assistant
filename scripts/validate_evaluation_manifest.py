"""Validate the thesis evaluation manifest without touching media files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


SPLITS = {"dev", "validation", "test"}
CATEGORIES = {"oral", "interview", "scenery"}
REQUIRED_VIDEO_FIELDS = {
    "video_id",
    "source_id",
    "family_id",
    "category",
    "split",
    "duration_seconds",
    "source_sha256",
    "local_path",
}


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_manifest(payload: dict, *, planning: bool = False) -> list[str]:
    errors: list[str] = []
    if payload.get("data_role") != "thesis_evaluation":
        fail(errors, "data_role 必须为 thesis_evaluation")
    if payload.get("status") not in {"planning", "locked"}:
        fail(errors, "status 必须为 planning 或 locked")
    if payload.get("status") == "locked" and planning:
        fail(errors, "--planning 不能用于已锁定清单")

    videos = payload.get("videos")
    if not isinstance(videos, list):
        fail(errors, "videos 必须是数组")
        videos = []
    video_ids: set[str] = set()
    family_splits: defaultdict[str, set[str]] = defaultdict(set)
    source_splits: defaultdict[str, set[str]] = defaultdict(set)
    hash_splits: defaultdict[str, set[str]] = defaultdict(set)
    counts = Counter()
    for index, video in enumerate(videos):
        prefix = f"videos[{index}]"
        if not isinstance(video, dict):
            fail(errors, f"{prefix} 必须是对象")
            continue
        missing = REQUIRED_VIDEO_FIELDS - video.keys()
        if missing:
            fail(errors, f"{prefix} 缺少字段 {sorted(missing)}")
        video_id = video.get("video_id")
        for field in ("video_id", "source_id", "family_id"):
            if not isinstance(video.get(field), str) or not video.get(field).strip():
                fail(errors, f"{prefix}.{field} 必须是非空字符串")
        if video_id in video_ids:
            fail(errors, f"重复 video_id {video_id}")
        if isinstance(video_id, str):
            video_ids.add(video_id)
        category = video.get("category")
        split = video.get("split")
        if category not in CATEGORIES:
            fail(errors, f"{prefix}.category 不在 {sorted(CATEGORIES)}")
        else:
            counts[(category, split)] += 1
        if split not in SPLITS:
            fail(errors, f"{prefix}.split 不在 {sorted(SPLITS)}")
        family_id = video.get("family_id")
        if isinstance(family_id, str) and split in SPLITS:
            family_splits[family_id].add(split)
        source_id = video.get("source_id")
        if isinstance(source_id, str) and source_id.strip() and split in SPLITS:
            source_splits[source_id].add(split)
        sha256 = video.get("source_sha256")
        if not isinstance(sha256, str) or len(sha256) != 64:
            fail(errors, f"{prefix}.source_sha256 必须是 64 位 SHA-256")
        elif sha256 == "0" * 64:
            fail(errors, f"{prefix}.source_sha256 仍是模板占位值")
        elif split in SPLITS:
            hash_splits[sha256].add(split)
        path = str(video.get("local_path", ""))
        if any(part in path.replace("\\", "/").split("/") for part in ("cache", "exports", "processed")):
            fail(errors, f"{prefix}.local_path 不能指向缓存、导出或处理中间目录")
        if not isinstance(video.get("duration_seconds"), (int, float)) or video.get("duration_seconds", 0) <= 0:
            fail(errors, f"{prefix}.duration_seconds 必须大于 0")
        if payload.get("status") == "locked":
            for field in ("shot_annotation_path", "subtitle_annotation_path",
                          "retrieval_annotation_path", "edit_request_annotation_path"):
                if not isinstance(video.get(field), str) or not video.get(field).strip():
                    fail(errors, f"{prefix}.{field} 在 locked 清单中不能为空")

    for family_id, splits in family_splits.items():
        if len(splits) > 1:
            fail(errors, f"family_id {family_id} 跨 split，存在数据泄漏风险")
    for source_id, splits in source_splits.items():
        if len(splits) > 1:
            fail(errors, f"source_id {source_id} 跨 split，存在数据泄漏风险")
    for sha256, splits in hash_splits.items():
        if len(splits) > 1:
            fail(errors, f"source_sha256 {sha256} 跨 split，存在数据泄漏风险")

    queries = payload.get("queries")
    if not isinstance(queries, list):
        fail(errors, "queries 必须是数组")
    else:
        query_ids: set[str] = set()
        for index, query in enumerate(queries):
            prefix = f"queries[{index}]"
            if not isinstance(query, dict):
                fail(errors, f"{prefix} 必须是对象")
                continue
            query_id = query.get("query_id")
            if query_id in query_ids:
                fail(errors, f"重复 query_id {query_id}")
            if isinstance(query_id, str):
                query_ids.add(query_id)
            if query.get("video_id") not in video_ids:
                fail(errors, f"{prefix}.video_id 不存在于 videos")
            if not isinstance(query.get("expected_shot_ids", []), list):
                fail(errors, f"{prefix}.expected_shot_ids 必须是数组")

    if payload.get("status") == "locked" and not planning:
        total = len(videos)
        if total < 100:
            fail(errors, f"locked 清单至少需要 100 段视频，当前为 {total}")
        for category, target in {"oral": 50, "interview": 30, "scenery": 20}.items():
            actual = sum(counts[(category, split)] for split in SPLITS)
            if actual != target:
                fail(errors, f"locked 清单 {category} 应为 {target} 段，当前为 {actual} 段")
        for split, target_ratio in {"dev": 0.6, "validation": 0.2, "test": 0.2}.items():
            actual_ratio = sum(counts[(category, split)] for category in CATEGORIES) / total if total else 0
            if abs(actual_ratio - target_ratio) > 0.05:
                fail(errors, f"locked 清单 {split} 比例 {actual_ratio:.3f} 偏离目标 {target_ratio:.3f} 超过 5 个百分点")
        if payload.get("status") == "planning":
            fail(errors, "locked 检查要求 status=locked")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--planning", action="store_true", help="允许空的规划模板，不检查 100 段锁定规模")
    parser.add_argument("--locked", action="store_true", help="按论文正式数据集要求检查")
    parser.add_argument("--annotations", action="store_true", help="同时校验清单引用的三层 JSONL 标注文件")
    args = parser.parse_args()
    if args.planning and args.locked:
        parser.error("--planning 和 --locked 不能同时使用")
    try:
        payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"读取清单失败: {exc}", file=sys.stderr)
        return 2
    errors = validate_manifest(payload, planning=args.planning)
    if args.annotations:
        from validate_evaluation_annotations import validate_annotation_manifest

        errors.extend(validate_annotation_manifest(args.manifest, allow_missing=args.planning))
    if args.locked and payload.get("status") != "locked":
        errors.append("--locked 检查要求 manifest.status=locked")
    if errors:
        print("❌ 验证集清单检查失败")
        for error in errors:
            print(f"- {error}")
        return 1
    print("✅ 验证集清单结构检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

