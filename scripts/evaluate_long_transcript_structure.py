"""Evaluate structural ASR quality on an engineering transcript.

This report measures coverage, gaps and phrase recovery. It has no human
transcription truth and must not be used as CER/WER or a thesis result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def phrase_occurrences(text: str, phrase: str) -> int:
    count = 0
    start = 0
    while True:
        index = text.find(phrase, start)
        if index < 0:
            return count
        count += 1
        start = index + max(1, len(phrase))


def evaluate(payload: list[dict], duration: float, phrases: list[tuple[str, int]]) -> dict:
    rows = sorted(payload, key=lambda row: float(row.get("start", 0)))
    ranges = [(float(row.get("start", 0)), float(row.get("end", 0))) for row in rows]
    overlaps = sum(1 for (_, end), (start, _) in zip(ranges, ranges[1:]) if start < end)
    gaps = [max(0.0, start - end) for (_, end), (start, _) in zip(ranges, ranges[1:])]
    words = [word for row in rows for word in row.get("words", [])]
    word_text = "".join(str(word.get("word", "")).strip() for word in words)
    subtitle_text = "".join(str(row.get("text", "")).replace(" ", "") for row in rows)
    phrase_report = []
    for phrase, expected in phrases:
        phrase_report.append({
            "phrase": phrase,
            "expected_occurrences": expected,
            "word_sequence_occurrences": phrase_occurrences(word_text, phrase),
            "single_subtitle_occurrences": phrase_occurrences(subtitle_text, phrase),
            "single_subtitle_rows": sum(phrase in str(row.get("text", "")) for row in rows),
        })
    ended_with_punctuation = sum(
        str(row.get("text", "")).rstrip().endswith(tuple("。！？!?")) for row in rows
    )
    last_end = max((end for _, end in ranges), default=0.0)
    return {
        "report_role": "engineering_structural_diagnostic",
        "human_transcript_truth_available": False,
        "subtitle_count": len(rows),
        "word_count": len(words),
        "duration_seconds": duration,
        "first_start_seconds": ranges[0][0] if ranges else None,
        "last_end_seconds": last_end,
        "tail_uncovered_seconds": max(0.0, duration - last_end),
        "overlap_count": overlaps,
        "max_inter_subtitle_gap_seconds": max(gaps, default=0.0),
        "gaps_at_least_4_seconds": sum(gap >= 4.0 for gap in gaps),
        "punctuation_ending_ratio": ended_with_punctuation / len(rows) if rows else 0.0,
        "phrases": phrase_report,
        "warning": "结构诊断不包含人工转写真值，不能解释为 CER、WER 或论文正式结果。",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument(
        "--phrase",
        action="append",
        default=[],
        metavar="文本=期望次数",
        help="可重复，统计词级连续文本和单条字幕中的出现次数",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.transcript.read_text(encoding="utf-8"))
    phrases = []
    for item in args.phrase:
        phrase, _, expected = item.rpartition("=")
        if not phrase or not expected.isdigit():
            parser.error(f"无效 --phrase {item!r}，格式应为 文本=期望次数")
        phrases.append((phrase, int(expected)))
    report = evaluate(payload, args.duration, phrases)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

