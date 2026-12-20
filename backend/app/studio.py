"""项目工作台。预览与下载共享同一份已完成的 MP4。"""

import re
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services.studio_plan import Plan, make_script, parse_instruction, visual_prompt
from backend.app.services.studio_render import render_timeline


def install_studio(app, root, store, load_project, load_video, search, queue, lock):
    exports = root / "exports"

    def media(path, base, filename=None):
        source = Path(path).resolve()
        if not source.is_relative_to(base.resolve()) or not source.is_file():
            raise HTTPException(404, "媒体不存在，请重新分析或导出")
        return FileResponse(source, filename=filename)

    @app.get("/projects/{project_id}/videos/{video_id}/media")
    def preview(project_id: str, video_id: str):
        _, video = load_video(project_id, video_id)
        base = "processed" if video.metadata.get("normalized_path") else "uploads"
        return media(video.source_path, root / base / project_id)

    @app.get("/projects/{project_id}/videos/{video_id}/frames/{shot_id}")
    def thumbnail(project_id: str, video_id: str, shot_id: str):
        _, video = load_video(project_id, video_id)
        shot = next((s for s in video.shots if s.shot_id == shot_id), None)
        if not shot or not shot.representative_frame:
            raise HTTPException(404, "镜头尚无代表帧")
        return media(shot.representative_frame, root / "processed" / project_id / video_id)

    @app.get("/projects/{project_id}/exports/{token}")
    def exported(project_id: str, token: str, download: bool = False):
        load_project(project_id)
        if not re.fullmatch("[0-9a-f]{32}", token):
            raise HTTPException(404, "成片编号无效")
        return media(exports / project_id / f"{token}.mp4", exports / project_id,
                     f"edit-{token[:8]}.mp4" if download else None)

    def candidates(project, query, provider=None):
        prompt = visual_prompt(query)
        result = search(project, {"query": prompt or query, "top_k": 10000}, provider)
        rows = result["results"]
        if prompt and result["strategy"].startswith("clip"):
            rows.sort(key=lambda r: -r["image_score"])
        if prompt:
            from backend.app.services.search_pipeline import search_project_lexical
            direct = search_project_lexical(project, query, 10)["results"]
            exact = [r for r in direct if r["score"] >= 0.98]
            seen = {(r["video_id"], r["shot_id"]) for r in exact}
            rows = exact + [r for r in rows if (r["video_id"], r["shot_id"]) not in seen]
        return rows

    @app.get("/projects/{project_id}/candidates")
    def find_shots(project_id: str, q: str):
        if not q.strip():
            raise HTTPException(422, "请输入检索内容")
        with lock:
            return candidates(load_project(project_id), q.strip())[:10]

    @app.post("/projects/{project_id}/plan")
    def propose(project_id: str, payload: dict):
        project = load_project(project_id)
        try:
            instruction = str(payload.get("instruction") or "")
            with lock:
                provider = build_clip_provider()
                plan = parse_instruction(project, instruction, lambda q: candidates(project, q, provider))
            return make_script(project, plan).to_dict()
        except ValidationError as exc:
            raise HTTPException(422, "请检查时长、转场和分辨率，支持 480p、720p、1080p") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def persist(project, script):
        store.snapshot(project, reason="before_studio_save")
        project.edit_scripts.append(script.to_dict())
        store.save(project)
        return script.to_dict()

    @app.post("/projects/{project_id}/timeline")
    def save(project_id: str, plan: Plan):
        with lock:
            project = load_project(project_id)
            try:
                return persist(project, make_script(project, plan))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @app.post("/projects/{project_id}/exports", status_code=202)
    def export(project_id: str, plan: Plan):
        def run():
            with lock:
                project = load_project(project_id)
                script = make_script(project, plan)
                script.metadata["output"] = render_timeline(project, script, exports)
                return persist(project, script)

        try:
            make_script(load_project(project_id), plan)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        task = queue.submit(f"export:{project_id}", run)
        return {"task_id": task.task_id}
