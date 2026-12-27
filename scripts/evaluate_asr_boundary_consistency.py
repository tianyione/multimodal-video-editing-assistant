"""生成 60/120/180 秒分块 ASR 接缝审查报告。

报告把同一真实长视频在各分块方案的边界上下文并列输出，并只做时间结构
诊断。人工转写真值、重复词、漏词和最终优选仍由审查人填写。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.artifact_contracts import sha256_file


def _number(value: str) -> float:
    return float(value)


def _block_path(directory: Path, start: float, end: float) -> Path | None:
    prefix = f"{start:g}-{end:g}-"
    candidates = sorted(path for path in directory.rglob(prefix + "*.json") if path.name != "acceptance_report.json")
    return candidates[0] if candidates else None


def load_run(directory: Path) -> dict:
    report = json.loads((directory / "acceptance_report.json").read_text(encoding="utf-8"))
    records: list[dict] = []
    blocks = report.get("published_blocks", [])
    for block in blocks:
        start, end = float(block["start"]), float(block["end"])
        path = _block_path(directory, start, end)
        if path is None:
            continue
        match = re.match(r"([0-9.]+)-([0-9.]+)-([0-9.]+)\.json$", path.name)
        if not match:
            continue
        left = max(0.0, start - 2.0)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for index, record in enumerate(payload.get("records", [])):
            local_start, local_end = float(record["start"]), float(record["end"])
            records.append({
                "record_id": f"{int(start):04d}_{index:04d}",
                "start": round(left + local_start, 4),
                "end": round(left + local_end, 4),
                "text": str(record.get("text", "")),
                "block_start": start,
                "block_end": end,
            })
    records.sort(key=lambda item: (item["start"], item["end"], item["record_id"]))
    overlaps = []
    gaps = []
    cross_block_overlaps = []
    for previous, current in zip(records, records[1:]):
        if current["start"] < previous["end"] - 0.05:
            item = {"previous": previous["record_id"], "current": current["record_id"],
                    "overlap_seconds": round(previous["end"] - current["start"], 4)}
            if previous["block_start"] == current["block_start"]:
                overlaps.append(item)
            else:
                cross_block_overlaps.append(item)
        if previous["block_start"] == current["block_start"] and current["start"] - previous["end"] > 1.0:
            gaps.append({"previous": previous["record_id"], "current": current["record_id"],
                         "gap_seconds": round(current["start"] - previous["end"], 4)})
    source_hash = report.get("source_sha256")
    if not source_hash and report.get("source"):
        source_path = Path(report["source"])
        if source_path.is_file():
            source_hash = sha256_file(source_path)
    return {
        "block_size_seconds": report["block_size_seconds"],
        "source_sha256": source_hash,
        "duration_seconds": report.get("duration_seconds"),
        "records": records,
        "structural": {
            "record_count": len(records),
            "overlap_count_within_block": len(overlaps),
            "cross_block_overlap_count": len(cross_block_overlaps),
            "gap_count_over_1s": len(gaps),
            "overlaps": overlaps,
            "cross_block_overlaps": cross_block_overlaps,
            "gaps": gaps,
        },
    }


def _context(records: list[dict], boundary: float, window: float) -> list[dict]:
    return [
        {
            "record_id": record["record_id"],
            "start": record["start"],
            "end": record["end"],
            "text": record["text"],
            "block_start": record["block_start"],
            "block_end": record["block_end"],
        }
        for record in records
        if record["end"] >= boundary - window and record["start"] <= boundary + window
    ]


def build_report(directories: list[Path], window: float = 3.0) -> dict:
    runs = {str(directory): load_run(directory) for directory in directories}
    source_hashes = {run["source_sha256"] for run in runs.values() if run["source_sha256"]}
    if len(source_hashes) > 1:
        raise ValueError("ASR 接缝报告的 source_sha256 不一致")
    boundaries = sorted({
        float(block["end"])
        for directory in directories
        for block in json.loads((directory / "acceptance_report.json").read_text(encoding="utf-8")).get("published_blocks", [])
        if float(block["end"]) < float(json.loads((directory / "acceptance_report.json").read_text(encoding="utf-8"))["duration_seconds"])
    })
    review_items = []
    for boundary in boundaries:
        review_items.append({
            "boundary_seconds": boundary,
            "window_seconds": window,
            "runs": {
                str(run["block_size_seconds"]): _context(run["records"], boundary, window)
                for run in runs.values()
            },
            "human_review": {
                "status": "pending",
                "reference_transcript": "",
                "duplicate_text": "",
                "omission_text": "",
                "timing_offset_seconds": None,
                "preferred_block_size_seconds": None,
                "reviewer_id": "",
                "notes": "需对照原音填写，不得直接把任一模型输出当作真值",
            },
        })
    return {
        "report_role": "engineering_segmented_asr_boundary_review",
        "human_transcript_truth_available": False,
        "source_sha256": next(iter(source_hashes), None),
        "window_seconds": window,
        "runs": {
            str(run["block_size_seconds"]): {
                "duration_seconds": run["duration_seconds"],
                "structural": run["structural"],
            }
            for run in runs.values()
        },
        "review_items": review_items,
        "warning": "该报告只提供接缝上下文和自动结构诊断，未提供人工转写真值，不能解释为 CER、WER 或论文正式结果。",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build_report([path.resolve() for path in args.directories], window=args.window)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "source_sha256": report["source_sha256"],
            "boundary_count": len(report["review_items"]),
            "output": str(args.output),
        }, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"❌ ASR 接缝报告失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
