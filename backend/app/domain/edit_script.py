"""Edit Script 的契约和校验结果结构。

脚本是自然语言指令和 FFmpeg 执行层之间的稳定中间表示。这里保持
Python 数据结构轻量，具体的 JSON Schema 和编译逻辑分别位于服务层。
"""

from dataclasses import dataclass, field
from typing import Any


ALLOWED_OPS = {"SELECT", "TRIM", "CONCAT", "DELETE_SILENCE", "SUBTITLE", "EXPORT"}


@dataclass
class ValidationIssue:
    category: str
    path: str
    message: str
    suggestion: str = ""


@dataclass
class ValidationResult:
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)


@dataclass
class EditScript:
    task: str
    clips: list[dict[str, Any]]
    version: int = 1
    target_duration_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EditScript":
        """从 API 或 JSON 文件恢复脚本。未知顶层字段放入 metadata。"""

        known = {"task", "clips", "version", "target_duration_seconds", "metadata"}
        metadata = dict(value.get("metadata") or {})
        metadata.update({key: val for key, val in value.items() if key not in known})
        return cls(
            task=str(value.get("task", "compose")),
            clips=list(value.get("clips") or []),
            version=int(value.get("version", 1)),
            target_duration_seconds=value.get("target_duration_seconds"),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "clips": self.clips,
            "version": self.version,
            "target_duration_seconds": self.target_duration_seconds,
            "metadata": self.metadata,
        }

