"""阶段产物契约、缓存键和预检报告。

这些结构只记录可验证的工程事实，不把目标指标写成实验结果。每次视频处理
都会生成一个 run_id，并将输入 hash、处理阶段、模型状态和产物路径写入 JSON，
方便断点排查、重复实验和论文结果复核。
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4


ARTIFACT_SCHEMA_VERSION = "0.2"


def utc_now() -> str:
    """返回带 UTC 时区的可排序时间戳。"""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    return uuid4().hex[:12]


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def installed_version(distribution: str) -> str:
    """读取已安装发行版版本，未安装时保留可解释的状态值。"""

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "uninstalled"


def build_cache_key(
    *,
    source_hash: str,
    stage: str,
    parameters: dict[str, Any] | None = None,
    model_version: str | None = None,
    prompt_version: str | None = None,
) -> str:
    """用输入、阶段和版本构成缓存键。

    该函数只生成键，不自动跳过处理。是否复用缓存由调用方根据产物完整性决定。
    """

    return stable_hash(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "source_hash": source_hash,
            "stage": stage,
            "parameters": parameters or {},
            "model_version": model_version or "unconfigured",
            "prompt_version": prompt_version or "none",
        }
    )


def artifact_info(path: str | Path, *, kind: str) -> dict[str, Any]:
    target = Path(path)
    result: dict[str, Any] = {"kind": kind, "path": str(target), "exists": target.exists()}
    if target.exists() and target.is_file():
        result.update({"size_bytes": target.stat().st_size, "sha256": sha256_file(target)})
    return result


def _stage_record(name: str, status: str, elapsed_seconds: float, **extra: Any) -> dict[str, Any]:
    record = {
        "name": name,
        "status": status,
        "elapsed_seconds": round(float(elapsed_seconds), 3),
    }
    record.update(extra)
    return record


def build_manifest(
    *,
    project_id: str,
    video_id: str,
    run_id: str,
    source_path: str | Path,
    source_hash: str,
    stages: Iterable[dict[str, Any]],
    artifacts: Iterable[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造一次处理运行的机器可读记录。"""

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": utc_now(),
        "project_id": project_id,
        "video_id": video_id,
        "input": {"source_path": str(source_path), "sha256": source_hash},
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pid": os.getpid(),
        },
        "stages": list(stages),
        "artifacts": list(artifacts),
        "metadata": metadata or {},
    }


def build_experiment_record(
    *,
    project_id: str,
    video_id: str,
    run_id: str,
    data_role: str,
    observed: dict[str, Any],
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """构造实验记录，明确区分实测事实和待验证目标。"""

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": "engineering_run",
        "created_at": utc_now(),
        "project_id": project_id,
        "video_id": video_id,
        "run_id": run_id,
        "data_role": data_role,
        "observed": observed,
        "targets": {
            "status": "not_evaluated",
            "message": "开题报告中的目标值需要在带真值标注的数据集上单独评测",
        },
        "notes": notes or [],
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return target


def build_preflight_report(
    *,
    normalized_path: str | Path,
    shots_path: str | Path,
    frames_dir: str | Path,
    index_path: str | Path | None,
    audio_present: bool,
    asr_status: str,
    visual_provider: str,
    shot_count: int,
) -> dict[str, Any]:
    """检查阶段产物是否齐全，并区分阻断项和可降级提示。"""

    normalized = Path(normalized_path)
    shots = Path(shots_path)
    frames = Path(frames_dir)
    index = Path(index_path) if index_path else None
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    if not normalized.exists():
        issues.append({"code": "missing_normalized_video", "message": "归一化视频不存在"})
    if not shots.exists():
        issues.append({"code": "missing_shots", "message": "镜头结果不存在"})
    if not frames.exists() or not any(frames.glob("*.jpg")):
        issues.append({"code": "missing_representative_frames", "message": "没有找到代表帧"})
    if index is None or not index.exists():
        warnings.append({"code": "missing_vector_index", "message": "向量索引不存在，检索只能使用降级策略"})
    if audio_present and asr_status not in {"success_isolated_environment", "imported_external_result", "edited"}:
        warnings.append({"code": "asr_pending", "message": f"有音频但 ASR 状态为 {asr_status}"})
    if visual_provider == "local_rule_fallback":
        warnings.append({"code": "visual_fallback", "message": "当前视觉描述为规则降级结果，不能作为正式模型评测"})
    if shot_count <= 0:
        issues.append({"code": "empty_shots", "message": "镜头数量为零"})

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at": utc_now(),
        "valid": not issues,
        "issues": issues,
        "warnings": warnings,
        "facts": {
            "normalized_exists": normalized.exists(),
            "shots_exists": shots.exists(),
            "representative_frame_count": len(list(frames.glob("*.jpg"))) if frames.exists() else 0,
            "index_exists": bool(index and index.exists()),
            "audio_present": audio_present,
            "asr_status": asr_status,
            "visual_provider": visual_provider,
            "shot_count": shot_count,
        },
    }


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "artifact_info",
    "build_cache_key",
    "build_manifest",
    "build_experiment_record",
    "build_preflight_report",
    "installed_version",
    "new_run_id",
    "sha256_file",
    "stable_hash",
    "utc_now",
    "write_json",
]
