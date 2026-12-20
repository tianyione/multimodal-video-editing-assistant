"""项目状态落盘接口。"""

import json
from dataclasses import asdict
from pathlib import Path

from backend.app.services.artifact_contracts import new_run_id, utc_now, write_json
from backend.app.domain.models import Project, Shot, Subtitle, TaskStatus, Video


class ProjectStore:
    def __init__(self, root: str = "data/projects"):
        self.root = Path(root)

    def save(self, project: Project) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{project.project_id}.json"
        temporary = target.with_suffix(f".{new_run_id()}.tmp")
        try:
            temporary.write_text(json.dumps(asdict(project), ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def snapshot(self, project: Project, reason: str) -> Path:
        """保存修改前快照，供字幕、脚本和实验结果回溯。"""

        history = self.root / "history" / project.project_id
        snapshot_path = history / f"{utc_now().replace(':', '').replace('+00:00', 'Z')}_{new_run_id()}.json"
        return write_json(
            snapshot_path,
            {
                "schema_version": "0.2",
                "created_at": utc_now(),
                "reason": reason,
                "project": asdict(project),
            },
        )

    def load(self, project_id: str) -> Project:
        target = self.root / f"{project_id}.json"
        if not target.exists():
            raise FileNotFoundError(target)
        data = json.loads(target.read_text(encoding="utf-8"))
        videos: list[Video] = []
        for video_data in data.get("videos", []):
            shots = [Shot(**shot) for shot in video_data.pop("shots", [])]
            subtitles = [Subtitle(**subtitle) for subtitle in video_data.pop("subtitles", [])]
            status = video_data.get("status", TaskStatus.PENDING)
            video_data["status"] = TaskStatus(status)
            video_data["shots"] = shots
            video_data["subtitles"] = subtitles
            videos.append(Video(**video_data))
        return Project(
            project_id=data["project_id"],
            name=data["name"],
            videos=videos,
            edit_scripts=data.get("edit_scripts", []),
            planning_requests=data.get("planning_requests", {}),
        )

    def list(self) -> list[Project]:
        if not self.root.exists():
            return []
        projects: list[Project] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                projects.append(self.load(path.stem))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return projects

