"""Run an isolated long-video ASR job and record resource evidence.

The result is an engineering stability record. It contains no human transcript
truth and must not be used as a thesis CER/WER result.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]


def process_snapshot(process: psutil.Process) -> dict:
    rss = 0
    cpu = 0.0
    pids = []
    details = []
    try:
        processes = [process, *process.children(recursive=True)]
    except (psutil.Error, OSError):
        processes = [process]
    for item in processes:
        try:
            rss += item.memory_info().rss
            cpu += item.cpu_percent(None)
            pids.append(item.pid)
            details.append({
                "pid": item.pid,
                "name": item.name(),
                "rss_bytes": item.memory_info().rss,
                "rss_mib": round(item.memory_info().rss / 1024 / 1024, 2),
            })
        except (psutil.Error, OSError):
            continue
    return {"rss_bytes": rss, "cpu_percent": cpu, "pids": pids, "processes": details}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--environment", default="video-assistant-asr")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=4 * 3600)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    conda = shutil.which("conda") or shutil.which("conda.exe")
    if not conda:
        raise RuntimeError("找不到 conda，无法启动隔离 ASR 环境")
    script = ROOT / "scripts" / "transcribe_with_isolated_env.py"
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    command = [
        conda, "run", "-n", args.environment, "python", str(script),
        "--source", str(source), "--output-dir", str(output), "--model", args.model,
    ]
    if args.language:
        command += ["--language", args.language]
    log_path = output / "process.log"
    samples_path = output / "resource_samples.jsonl"
    started = time.perf_counter()
    samples = []
    peak_rss = 0
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(command, stdout=log_handle,
                                   stderr=subprocess.STDOUT, env=env)
        try:
            while process.poll() is None:
                if time.perf_counter() - started > args.timeout:
                    process.kill()
                    raise TimeoutError(f"ASR 运行超过 {args.timeout} 秒")
                snapshot = process_snapshot(psutil.Process(process.pid))
                snapshot["elapsed_seconds"] = round(time.perf_counter() - started, 3)
                snapshot["rss_mib"] = round(snapshot["rss_bytes"] / 1024 / 1024, 2)
                peak_rss = max(peak_rss, snapshot["rss_bytes"])
                samples.append(snapshot)
                time.sleep(max(0.1, args.interval))
        finally:
            return_code = process.wait()
    elapsed = round(time.perf_counter() - started, 3)
    samples_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples), encoding="utf-8")
    transcript = output / "transcript.json"
    subtitle_count = None
    first_start = None
    last_end = None
    if transcript.is_file():
        records = json.loads(transcript.read_text(encoding="utf-8"))
        subtitle_count = len(records)
        if records:
            first_start = records[0].get("start")
            last_end = records[-1].get("end")
    report = {
        "report_role": "engineering_long_asr_acceptance",
        "human_transcript_truth_available": False,
        "source": str(source),
        "output_dir": str(output),
        "model": args.model,
        "language": args.language,
        "return_code": return_code,
        "elapsed_seconds": elapsed,
        "peak_process_tree_rss_mib": round(peak_rss / 1024 / 1024, 2),
        "resource_sample_count": len(samples),
        "subtitle_count": subtitle_count,
        "first_start_seconds": first_start,
        "last_end_seconds": last_end,
        "warning": "工程稳定性记录，没有人工转写真值，不能解释为 CER、WER 或论文正式结果。",
    }
    (output / "acceptance_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if return_code == 0 and transcript.is_file() else 1


if __name__ == "__main__":
    raise SystemExit(main())

