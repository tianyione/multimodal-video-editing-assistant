"""能力接口。

这里只定义系统依赖的能力，不绑定具体视觉模型、云服务或供应商。
"""

from typing import Protocol, Sequence

from backend.app.domain.models import Shot


class ShotDetector(Protocol):
    def detect(self, video_path: str) -> Sequence[Shot]: ...


class SpeechRecognizer(Protocol):
    def transcribe(self, video_path: str) -> dict: ...


class VisualDescriber(Protocol):
    def describe(self, frame_paths: Sequence[str]) -> Sequence[str]: ...


class EmbeddingIndexer(Protocol):
    def build(self, records: Sequence[dict]) -> str: ...


class RenderCompiler(Protocol):
    def compile(self, script: dict, project: dict) -> list[str]: ...

