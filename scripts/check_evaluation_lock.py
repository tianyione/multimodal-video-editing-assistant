"""执行论文独立验证集锁定前的组合式检查。

脚本不会修改 manifest 状态。它把当前清单临时按 locked 规则检查，再严格
检查四类人工标注和本地媒体一致性，给出可以直接修复的缺口列表。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.audit_evaluation_media import audit_manifest
    from scripts.report_evaluation_annotation_progress import build_report
    from scripts.validate_evaluation_annotations import validate_annotation_manifest
    from scripts.validate_evaluation_manifest import validate_manifest
except ModuleNotFoundError:
    from audit_evaluation_media import audit_manifest
    from report_evaluation_annotation_progress import build_report
    from validate_evaluation_annotations import validate_annotation_manifest
    from validate_evaluation_manifest import validate_manifest


def build_lock_report(manifest_path: Path) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(payload)
    candidate["status"] = "locked"
    manifest_errors = validate_manifest(candidate, planning=False)
    annotation_errors = validate_annotation_manifest(manifest_path, allow_missing=False)
    media_rows = audit_manifest(manifest_path, allow_missing=False)
    media_errors = [
        f"{row['video_id']}：{row.get('error', '媒体审计失败')}"
        for row in media_rows if row.get("status") != "ok"
    ]
    progress = build_report(manifest_path)
    blockers = [
        *[f"清单：{item}" for item in manifest_errors],
        *[f"标注：{item}" for item in annotation_errors],
        *[f"媒体：{item}" for item in media_errors],
    ]
    return {
        "schema_version": "evaluation-lock-preflight-0.1",
        "generated_at": date.today().isoformat(),
        "manifest": str(manifest_path),
        "current_status": payload.get("status"),
        "ready_for_lock": not blockers,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "details": {
            "manifest_errors": manifest_errors,
            "annotation_errors": annotation_errors,
            "media_errors": media_errors,
            "media_ok_count": sum(row.get("status") == "ok" for row in media_rows),
            "annotation_progress": {
                "video_count": progress["video_count"],
                "complete_video_count": progress["annotation_complete_video_count"],
                "pending_video_count": progress["annotation_pending_video_count"],
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/cache/evaluation_lock_preflight_20261226.json"))
    args = parser.parse_args()
    try:
        report = build_lock_report(args.manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"❌ 锁定前检查无法完成：{exc}", file=sys.stderr)
        return 2
    if report["ready_for_lock"]:
        print("✅ 独立验证集已满足锁定前检查，可以在人工确认后把 status 改为 locked")
        print(f"报告：{args.output}")
        return 0
    print(f"❌ 独立验证集尚不能锁定，共 {report['blocker_count']} 个缺口")
    for item in report["blockers"][:20]:
        print(f"- {item}")
    if report["blocker_count"] > 20:
        print(f"- 其余 {report['blocker_count'] - 20} 个缺口见报告")
    print(f"报告：{args.output}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
