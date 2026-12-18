"""从国内 Hugging Face 镜像分段下载 OpenAI CLIP ViT-B/32 权重。

默认使用 hf-mirror.com 上与 OpenAI 官方 checkpoint SHA-256 一致的副本。
分段文件写入 output 同目录的 `.parts` 目录，支持中断后继续下载。权重
完成后会校验 SHA-256，模型文件应放在被 gitignore 排除的 models/ 目录。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, install_opener, urlopen


DEFAULT_URL = "https://hf-mirror.com/gpt-omni/mini-omni2/resolve/main/ViT-B-32.pt"
DEFAULT_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
DEFAULT_SIZE = 353_976_522


def request(url: str, *, method: str = "GET", headers: dict[str, str] | None = None):
    return urlopen(Request(url, method=method, headers=headers or {}), timeout=60)


def remote_size(url: str) -> int:
    try:
        with request(url, method="HEAD") as response:
            value = response.headers.get("Content-Length")
            if value:
                return int(value)
    except (HTTPError, URLError, TimeoutError, ValueError):
        pass
    with request(url, headers={"Range": "bytes=0-0"}) as response:
        content_range = response.headers.get("Content-Range", "")
        total = content_range.rsplit("/", 1)[-1]
        if total.isdigit():
            return int(total)
    raise RuntimeError("无法读取权重文件大小")


def download_part(url: str, part_path: Path, index: int, start: int, end: int, total: int) -> None:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return
    part_path.unlink(missing_ok=True)
    headers = {"Range": f"bytes={start}-{end}"}
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            with request(url, headers=headers) as response:
                if response.status != 206:
                    raise RuntimeError(f"分段 {index} 未返回 206，实际状态 {response.status}")
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(f"分段 {index} 的 Content-Range 不匹配：{content_range}")
                with part_path.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if part_path.stat().st_size != expected:
                raise RuntimeError(f"分段 {index} 大小错误：{part_path.stat().st_size}/{expected}")
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            part_path.unlink(missing_ok=True)
            if attempt == 5:
                break
    raise RuntimeError(f"分段 {index} 下载失败：{last_error}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, output: Path, expected_sha256: str, workers: int, chunk_size: int, expected_size: int | None) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    total = expected_size or remote_size(url)
    if output.exists() and output.stat().st_size == total and sha256_file(output) == expected_sha256:
        return {"status": "already_verified", "path": str(output), "bytes": total, "sha256": expected_sha256}
    if output.exists():
        output.unlink()
    parts_dir = output.parent / f".{output.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(total - 1, start + chunk_size - 1)) for start in range(0, total, chunk_size)]
    print(f"准备下载 {total / 1024 / 1024:.1f} MiB，分为 {len(ranges)} 段，并发数 {workers}")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = []
        for index, (start, end) in enumerate(ranges):
            futures.append(
                pool.submit(download_part, url, parts_dir / f"part-{index:04d}.bin", index, start, end, total)
            )
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            print(f"已完成分段 {completed}/{len(futures)}")
    with output.open("wb") as target:
        for index in range(len(ranges)):
            part = parts_dir / f"part-{index:04d}.bin"
            with part.open("rb") as source:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    actual_sha256 = sha256_file(output)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"SHA-256 校验失败：{actual_sha256} != {expected_sha256}")
    shutil.rmtree(parts_dir, ignore_errors=True)
    return {"status": "downloaded_and_verified", "path": str(output), "bytes": total, "sha256": actual_sha256}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=Path("models/clip/ViT-B-32.pt"))
    parser.add_argument("--sha256", default=DEFAULT_SHA256)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size-mib", type=int, default=16)
    args = parser.parse_args()
    # Windows 环境的 NO_PROXY 常包含 ::1，旧版 urllib/httpx 会把它误解析为端口。
    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    result = download(
        args.url,
        args.output,
        args.sha256.lower(),
        args.workers,
        args.chunk_size_mib * 1024 * 1024,
        args.size,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
