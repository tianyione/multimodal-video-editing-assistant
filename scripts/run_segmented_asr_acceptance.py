"""Run the project's persistent 120-second ASR block path with sampling."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from threading import Event

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.media_tools import probe_media
from backend.app.services.speech_blocks import stream
from backend.app.services.artifact_contracts import sha256_file


def git_commit(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def model_manifest(model: str) -> dict:
    path = Path(model).resolve()
    if not path.exists():
        return {"path": str(path), "exists": False}
    files = [item for item in path.rglob("*") if item.is_file()]
    return {
        "path": str(path),
        "exists": True,
        "file_count": len(files),
        "total_bytes": sum(item.stat().st_size for item in files),
    }


def snapshot(root: psutil.Process) -> dict:
    total = 0
    details = []
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        processes = [root]
    for process in processes:
        try:
            rss = process.memory_info().rss
            total += rss
            details.append({"pid": process.pid, "name": process.name(), "rss_mib": round(rss / 1024 / 1024, 2)})
        except psutil.Error:
            continue
    return {"rss_mib": round(total / 1024 / 1024, 2), "processes": details}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--size", type=int, default=120)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = probe_media(source)
    duration = float(metadata["format"]["duration"])
    stop = Event()
    published: list[dict] = []
    failure: list[str] = []

    def publish(start: float, end: float, cues: list[dict]) -> None:
        published.append({"start": start, "end": end, "cue_count": len(cues)})

    def run() -> None:
        try:
            stream(source, duration, output, args.model, args.language, publish, stop, size=args.size)
        except Exception as exc:
            failure.append(f"{type(exc).__name__}: {exc}")

    started = time.perf_counter()
    thread = threading.Thread(target=run, name="segmented-asr", daemon=True)
    thread.start()
    samples = []
    root = psutil.Process(os.getpid())
    while thread.is_alive():
        row = snapshot(root)
        row["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        samples.append(row)
        time.sleep(max(0.2, args.interval))
    thread.join()
    elapsed = round(time.perf_counter() - started, 3)
    (output / "resource_samples.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples), encoding="utf-8"
    )
    report = {
        "report_role": "engineering_segmented_asr_acceptance",
        "human_transcript_truth_available": False,
        "source": str(source),
        "source_sha256": sha256_file(source),
        "duration_seconds": duration,
        "model": args.model,
        "model_manifest": model_manifest(args.model),
        "language": args.language,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(ROOT),
        "runner_sha256": sha256_file(Path(__file__)),
        "block_size_seconds": args.size,
        "elapsed_seconds": elapsed,
        "peak_process_tree_rss_mib": max((row["rss_mib"] for row in samples), default=0),
        "resource_sample_count": len(samples),
        "published_blocks": published,
        "failure": failure,
        "warning": "工程稳定性记录，没有人工转写真值，不能解释为 CER、WER 或论文正式结果。",
    }
    (output / "acceptance_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failure else 1


if __name__ == "__main__":
    raise SystemExit(main())

