"""在 video-assistant-asr 环境中执行 Faster-Whisper 转写。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# httpx 在旧版环境下解析带 IPv6 通配符的 NO_PROXY 可能报 Invalid port。
# 隔离环境只需要访问模型下载站点和本地文件，这里固定为兼容格式。
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

from backend.app.services.asr_pipeline import transcribe_to_srt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--language", default=None)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records, srt = transcribe_to_srt(args.source, model_name=args.model, language=args.language)
    (output / "transcript.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "subtitle.srt").write_text(srt, encoding="utf-8")
    print(output)
    print(f"segments={len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
