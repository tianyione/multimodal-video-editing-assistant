"""本机阶段复用。只登记已生成的原始产物，不缓存项目或用户编辑。"""

import json
import os
import shutil
import sys
from pathlib import Path

from backend.app.services.artifact_contracts import new_run_id, sha256_file, stable_hash


CACHE_RECORD_SCHEMA_VERSION = "stage-cache-1.0"


def file_version(path):
    item = Path(path)
    if not item.is_file():
        return None
    stat = item.stat()
    return str(item.resolve()), stat.st_size, stat.st_mtime_ns


def asr_version(model, language):
    env = Path(sys.prefix) / "envs/video-assistant-asr/Lib/site-packages"
    libraries = sorted(p.name for prefix in ("faster_whisper", "ctranslate2")
                       for p in env.glob(prefix + "-*.dist-info"))
    sources = [Path(__file__).with_name(name) for name in ("asr_pipeline.py", "subtitle_pipeline.py")]
    weights = [file_version(Path(model) / f) for f in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")]
    return [model, language, libraries, weights, [sha256_file(p) for p in sources]]


class StageCache:
    def __init__(self, root, destination, source_hash):
        self.root = Path(root).resolve()
        self.destination = destination.resolve()
        self.source_hash = source_hash
        self.hits = []
        self.enabled = os.getenv("VIDEO_ASSISTANT_REUSE", "1") == "1"

    def _record(self, stage, version):
        key = stable_hash([1, self.source_hash, stage, version])
        return self.root / "_reuse" / (key + ".json")

    def restore(self, stage, version, names):
        if not self.enabled:
            return False
        try:
            record = json.loads(self._record(stage, version).read_text(encoding="utf8"))
            if record.get("schema_version") not in {None, CACHE_RECORD_SCHEMA_VERSION}:
                return False
            if record.get("source_hash") is not None and record.get("source_hash") != self.source_hash:
                return False
            if record.get("stage") is not None and record.get("stage") != stage:
                return False
            if record.get("version_hash") is not None:
                if record.get("version_hash") != stable_hash(version):
                    return False
            elif record.get("version") is not None:
                # 兼容旧记录，JSON 会把 tuple 转为 list，使用稳定序列化比较。
                if stable_hash(record.get("version")) != stable_hash(version):
                    return False
            folder = (self.root / record["folder"]).resolve()
            if not folder.is_relative_to(self.root) or folder == self.destination:
                return False
            for name in names:
                path = (folder / name).resolve()
                if not path.is_relative_to(folder) or sha256_file(path) != record["files"][name]:
                    return False
            temporary_files = []
            ready_files = []
            try:
                for name in names:
                    target = self.destination / name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    temporary = target.with_name(target.name + "." + new_run_id() + ".tmp")
                    temporary_files.append((temporary, target))
                    shutil.copyfile(folder / name, temporary)
                    ready_files.append((temporary, target))
                for temporary, target in ready_files:
                    temporary.replace(target)
            finally:
                for temporary, _ in temporary_files:
                    temporary.unlink(missing_ok=True)
            self.hits.append(stage)
            return True
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return False

    def remember(self, stage, version, names):
        if not self.enabled:
            return
        path = self._record(stage, version)
        try:
            record = dict(schema_version=CACHE_RECORD_SCHEMA_VERSION,
                          source_hash=self.source_hash, stage=stage, version=version,
                          version_hash=stable_hash(version),
                          folder=str(self.destination.relative_to(self.root)),
                          files={name: sha256_file(self.destination / name) for name in names})
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix("." + new_run_id() + ".tmp")
            temporary.write_text(json.dumps(record), encoding="utf8")
            temporary.replace(path)
        except OSError:
            # 缓存目录不可写时，当前项目仍可使用。
            return
