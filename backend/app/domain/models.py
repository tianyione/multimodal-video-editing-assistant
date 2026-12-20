"""核心领域数据结构。

模型保持轻量，便于先固定项目状态和脚本契约，再接入真实处理器。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Shot:
    shot_id: str
    start_seconds: float
    end_seconds: float
    transition_type: str | None = None
    representative_frame: str | None = None
    description: str | None = None
    transcript: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Subtitle:
    subtitle_id: str
    text: str
    start_seconds: float
    end_seconds: float
    style: str = "default"
    words: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Video:
    video_id: str
    source_path: str
    duration_seconds: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_sample_rate: int | None = None
    shots: list[Shot] = field(default_factory=list)
    subtitles: list[Subtitle] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING


@dataclass
class Project:
    project_id: str
    name: str
    videos: list[Video] = field(default_factory=list)
    edit_scripts: list[dict[str, Any]] = field(default_factory=list)
    planning_requests: dict[str, dict[str, Any]] = field(default_factory=dict)

