"""校验论文评测清单引用的三层人工标注文件。

三层协议由镜头边界、语音字幕和内容需求组成。内容需求层拆成检索查询与
自动剪辑需求两种 JSONL 文件，便于分别计算检索和剪辑指标。该脚本只读
清单与标注，不读取或修改原始媒体。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REVIEW_STATUSES = {"pending", "single_review", "double_checked", "adjudicated"}
TRANSITIONS = {"start", "hard_cut", "fade", "dissolve", "wipe", "unknown"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _load_records(path: Path) -> tuple[list[dict], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return [], [f"文件不存在：{path}"]
    try:
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload if isinstance(payload, list) else [payload]
        else:
            records = []
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    errors.append(f"{path.name}:{line_number} JSON 无效：{exc.msg}")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return [], [f"读取 {path} 失败：{exc}"]
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            errors.append(f"{path.name} 第 {index} 条必须是对象")
    return [item for item in records if isinstance(item, dict)], errors


def _check_common(record: dict, video_id: str, path: Path, index: int, errors: list[str]) -> None:
    prefix = f"{path.name}[{index}]"
    if record.get("video_id") != video_id:
        errors.append(f"{prefix}.video_id 必须为 {video_id}")
    if not _nonempty(record.get("annotator_id")):
        errors.append(f"{prefix}.annotator_id 不能为空")
    if record.get("review_status") not in REVIEW_STATUSES:
        errors.append(f"{prefix}.review_status 不在 {sorted(REVIEW_STATUSES)}")


def _check_interval(record: dict, prefix: str, duration: float, errors: list[str]) -> None:
    start, end = record.get("start_seconds"), record.get("end_seconds")
    if not _number(start) or not _number(end):
        errors.append(f"{prefix} 必须包含数值型 start_seconds/end_seconds")
        return
    if start < 0 or end <= start:
        errors.append(f"{prefix} 时间区间必须满足 0 <= start < end")
    if duration > 0 and end > duration + 0.05:
        errors.append(f"{prefix} end_seconds 超过视频时长 {duration:.3f} 秒")


def _check_shots(records: list[dict], video_id: str, duration: float, path: Path, errors: list[str]) -> set[str]:
    ids: set[str] = set()
    intervals: list[tuple[float, float, str]] = []
    for index, record in enumerate(records, 1):
        prefix = f"{path.name}[{index}]"
        _check_common(record, video_id, path, index, errors)
        shot_id = record.get("shot_id")
        if not _nonempty(shot_id):
            errors.append(f"{prefix}.shot_id 不能为空")
        elif shot_id in ids:
            errors.append(f"{prefix}.shot_id 重复：{shot_id}")
        else:
            ids.add(shot_id)
        _check_interval(record, prefix, duration, errors)
        transition = record.get("transition_type")
        if transition not in TRANSITIONS:
            errors.append(f"{prefix}.transition_type 不在 {sorted(TRANSITIONS)}")
        representative = record.get("representative_frame_seconds")
        if representative is not None and not _number(representative):
            errors.append(f"{prefix}.representative_frame_seconds 必须为数字")
        if _number(record.get("start_seconds")) and _number(record.get("end_seconds")):
            intervals.append((float(record["start_seconds"]), float(record["end_seconds"]), str(shot_id)))
    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if current[0] < previous[1] - 0.05:
            errors.append(f"{path.name} 镜头区间重叠：{previous[2]} 与 {current[2]}")
    return ids


def _check_subtitles(records: list[dict], video_id: str, duration: float, path: Path, errors: list[str]) -> None:
    ids: set[str] = set()
    for index, record in enumerate(records, 1):
        prefix = f"{path.name}[{index}]"
        _check_common(record, video_id, path, index, errors)
        subtitle_id = record.get("subtitle_id")
        if not _nonempty(subtitle_id):
            errors.append(f"{prefix}.subtitle_id 不能为空")
        elif subtitle_id in ids:
            errors.append(f"{prefix}.subtitle_id 重复：{subtitle_id}")
        else:
            ids.add(subtitle_id)
        _check_interval(record, prefix, duration, errors)
        if not _nonempty(record.get("text")):
            errors.append(f"{prefix}.text 不能为空")
        if record.get("is_overlap_speech") is not None and not isinstance(record.get("is_overlap_speech"), bool):
            errors.append(f"{prefix}.is_overlap_speech 必须为布尔值")


def _shot_list(record: dict, field: str, prefix: str, shot_ids: set[str], errors: list[str]) -> None:
    values = record.get(field, [])
    if not isinstance(values, list) or any(not _nonempty(value) for value in values):
        errors.append(f"{prefix}.{field} 必须是字符串数组")
        return
    unknown = sorted(set(values) - shot_ids) if shot_ids else []
    if unknown:
        errors.append(f"{prefix}.{field} 引用了不存在的镜头：{unknown}")


def _check_retrieval(records: list[dict], video_id: str, shot_ids: set[str], path: Path, errors: list[str]) -> None:
    ids: set[str] = set()
    for index, record in enumerate(records, 1):
        prefix = f"{path.name}[{index}]"
        _check_common(record, video_id, path, index, errors)
        query_id = record.get("query_id")
        if not _nonempty(query_id):
            errors.append(f"{prefix}.query_id 不能为空")
        elif query_id in ids:
            errors.append(f"{prefix}.query_id 重复：{query_id}")
        else:
            ids.add(query_id)
        if not _nonempty(record.get("query")):
            errors.append(f"{prefix}.query 不能为空")
        for field in ("expected_shot_ids", "acceptable_shot_ids", "forbidden_shot_ids"):
            _shot_list(record, field, prefix, shot_ids, errors)
        expected = set(record.get("expected_shot_ids") or [])
        forbidden = set(record.get("forbidden_shot_ids") or [])
        if expected & forbidden:
            errors.append(f"{prefix} expected_shot_ids 与 forbidden_shot_ids 不能重叠")


def _check_edit_requests(records: list[dict], video_id: str, shot_ids: set[str], duration: float, path: Path, errors: list[str]) -> None:
    ids: set[str] = set()
    for index, record in enumerate(records, 1):
        prefix = f"{path.name}[{index}]"
        _check_common(record, video_id, path, index, errors)
        request_id = record.get("request_id")
        if not _nonempty(request_id):
            errors.append(f"{prefix}.request_id 不能为空")
        elif request_id in ids:
            errors.append(f"{prefix}.request_id 重复：{request_id}")
        else:
            ids.add(request_id)
        if not _nonempty(record.get("instruction")):
            errors.append(f"{prefix}.instruction 不能为空")
        segments = record.get("expected_segments")
        if not isinstance(segments, list) or not segments:
            errors.append(f"{prefix}.expected_segments 必须是非空数组")
            continue
        for segment_index, segment in enumerate(segments, 1):
            segment_prefix = f"{prefix}.expected_segments[{segment_index}]"
            if not isinstance(segment, dict):
                errors.append(f"{segment_prefix} 必须是对象")
                continue
            _check_interval(segment, segment_prefix, duration, errors)
            values = segment.get("must_keep_shot_ids", [])
            if not isinstance(values, list) or any(not _nonempty(value) for value in values):
                errors.append(f"{segment_prefix}.must_keep_shot_ids 必须是字符串数组")
            elif shot_ids:
                unknown = sorted(set(values) - shot_ids)
                if unknown:
                    errors.append(f"{segment_prefix}.must_keep_shot_ids 引用了不存在的镜头：{unknown}")


def validate_annotation_file(path: Path, kind: str, *, video_id: str, duration: float,
                            shot_ids: set[str] | None = None) -> list[str]:
    records, errors = _load_records(path)
    if not records:
        errors.append(f"{path.name} 至少需要一条标注记录")
        return errors
    expected_schema = {
        "shot": "shot-annotation-1.0",
        "subtitle": "subtitle-annotation-1.0",
        "retrieval": "retrieval-annotation-1.0",
        "edit_request": "edit-request-annotation-1.0",
    }.get(kind)
    for index, record in enumerate(records, 1):
        prefix = f"{path.name}[{index}]"
        if record.get("schema_version") != expected_schema:
            errors.append(f"{prefix}.schema_version 必须为 {expected_schema}")
        if record.get("data_role") != "thesis_evaluation_annotation":
            errors.append(f"{prefix}.data_role 必须为 thesis_evaluation_annotation")
    if kind == "shot":
        _check_shots(records, video_id, duration, path, errors)
    elif kind == "subtitle":
        _check_subtitles(records, video_id, duration, path, errors)
    elif kind == "retrieval":
        _check_retrieval(records, video_id, shot_ids or set(), path, errors)
    elif kind == "edit_request":
        _check_edit_requests(records, video_id, shot_ids or set(), duration, path, errors)
    else:
        errors.append(f"不支持的标注类型：{kind}")
    return errors


def validate_annotation_manifest(manifest_path: Path, *, allow_missing: bool = False) -> list[str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = ROOT
    errors: list[str] = []
    for index, video in enumerate(payload.get("videos", [])):
        video_id = str(video.get("video_id", ""))
        duration = float(video.get("duration_seconds") or 0)
        paths = {
            "shot": video.get("shot_annotation_path"),
            "subtitle": video.get("subtitle_annotation_path"),
            "retrieval": video.get("retrieval_annotation_path"),
            "edit_request": video.get("edit_request_annotation_path"),
        }
        loaded_shot_ids: set[str] = set()
        shot_path = paths["shot"]
        if isinstance(shot_path, str) and shot_path:
            resolved = (root / shot_path).resolve()
            if not (not resolved.is_file() and allow_missing and "pending" in resolved.name):
                shot_errors = validate_annotation_file(resolved, "shot", video_id=video_id, duration=duration)
                errors.extend(f"videos[{index}] {error}" for error in shot_errors)
                if not shot_errors:
                    records, _ = _load_records(resolved)
                    loaded_shot_ids = {str(item.get("shot_id")) for item in records}
        for kind in ("subtitle", "retrieval", "edit_request"):
            value = paths[kind]
            if not isinstance(value, str) or not value:
                errors.append(f"videos[{index}] 缺少 {kind} 标注路径")
                continue
            resolved = (root / value).resolve()
            if not resolved.is_file() and allow_missing and "pending" in resolved.name:
                continue
            file_errors = validate_annotation_file(
                resolved, kind, video_id=video_id, duration=duration, shot_ids=loaded_shot_ids,
            )
            errors.extend(f"videos[{index}] {error}" for error in file_errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--allow-pending", action="store_true", help="允许 planning 清单中的 pending 占位路径")
    args = parser.parse_args()
    try:
        errors = validate_annotation_manifest(args.manifest, allow_missing=args.allow_pending)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"❌ 标注清单读取失败：{exc}", file=sys.stderr)
        return 2
    if errors:
        print("❌ 三层人工标注校验失败")
        for error in errors:
            print(f"- {error}")
        return 1
    print("✅ 三层人工标注文件校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
