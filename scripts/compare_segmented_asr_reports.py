"""Summarize comparable segmented ASR acceptance reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def load(directory: Path) -> dict:
    report = json.loads((directory / "acceptance_report.json").read_text(encoding="utf-8"))
    blocks = report.get("published_blocks", [])
    texts = []
    for path in directory.rglob("*.json"):
        if path.name == "acceptance_report.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "records" in payload:
            texts.extend(str(record.get("text", "")).replace(" ", "") for record in payload["records"])
    joined_text = "".join(texts)
    return {
        "block_size_seconds": report["block_size_seconds"],
        "duration_seconds": report["duration_seconds"],
        "elapsed_seconds": report["elapsed_seconds"],
        "peak_process_tree_rss_mib": report["peak_process_tree_rss_mib"],
        "published_block_count": len(blocks),
        "cue_count_sum": sum(int(block.get("cue_count", 0)) for block in blocks),
        "text_char_count": len(joined_text),
        "text_sha256": hashlib.sha256(joined_text.encode("utf-8")).hexdigest(),
        "first_result_seconds": blocks[0]["end"] if blocks else None,
        "last_result_seconds": blocks[-1]["end"] if blocks else None,
        "failure_count": len(report.get("failure", [])),
        "source_sha256": report.get("source_sha256"),
        "git_commit": report.get("git_commit"),
        "model_manifest": report.get("model_manifest"),
        "report_path": str(directory / "acceptance_report.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = sorted((load(path) for path in args.directories), key=lambda row: row["block_size_seconds"])
    hash_presence = [bool(row.get("source_sha256")) for row in rows]
    source_hashes = {row["source_sha256"] for row in rows if row.get("source_sha256")}
    if any(hash_presence) and not all(hash_presence):
        print("❌ 分块 ASR 报告的 source_sha256 字段不完整，不能混合新旧报告。", file=sys.stderr)
        return 1
    if len(source_hashes) > 1:
        print("❌ 分块 ASR 报告的 source_sha256 不一致，不能合并比较。", file=sys.stderr)
        return 1
    result = {
        "report_role": "engineering_segmented_asr_comparison",
        "same_source_required": True,
        "human_transcript_truth_available": False,
        "source_sha256": next(iter(source_hashes), None),
        "rows": rows,
        "selection_note": "仅按耗时、首批交付、块数和资源峰值比较，未包含人工字幕真值。",
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

