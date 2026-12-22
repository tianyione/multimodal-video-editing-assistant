"""本机阶段复用。只登记已生成的原始产物，不缓存项目或用户编辑。"""

import json
import os
import shutil
import sys
from pathlib import Path

from backend.app.services.artifact_contracts import new_run_id, sha256_file, stable_hash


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
            folder = (self.root / record["folder"]).resolve()
            if not folder.is_relative_to(self.root) or folder == self.destination:
                return False
            for name in names:
                path = (folder / name).resolve()
                if not path.is_relative_to(folder) or sha256_file(path) != record["files"][name]:
                    return False
            for name in names:
                target = self.destination / name
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(folder / name, target)
            self.hits.append(stage)
            return True
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return False

    def remember(self, stage, version, names):
        if not self.enabled:
            return
        path = self._record(stage, version)
        try:
            record = dict(folder=str(self.destination.relative_to(self.root)),
                          files={name: sha256_file(self.destination / name) for name in names})
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix("." + new_run_id() + ".tmp")
            temporary.write_text(json.dumps(record), encoding="utf8")
            temporary.replace(path)
        except OSError:
            # 缓存目录不可写时，当前项目仍可使用。
            return
