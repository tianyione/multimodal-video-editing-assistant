"""项目工作台。预览与下载共享同一份已完成的 MP4。"""

import re
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.app.services.clip_embedding import build_clip_provider
from backend.app.services import instruction_planner as planner
from backend.app.services.artifact_contracts import utc_now
from backend.app.services.content_selection import add_dialogue, confident
from backend.app.services.studio_plan import SCENES, Plan, make_script, parse_instruction
from backend.app.services.studio_render import render_timeline


def install_studio(app, root, store, load_project, load_video, search, queue, lock, instruction_provider=None):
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
        return media(video.metadata.get("normalized_path") or video.source_path, root / base / project_id)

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

    @app.get("/projects/{project_id}/exports/{token}/subtitles/{fmt}")
    def captions(project_id: str, token: str, fmt: str):
        load_project(project_id)
        if fmt not in ("srt", "ass") or not re.fullmatch("[0-9a-f]{32}", token):
            raise HTTPException(404, "字幕不存在")
        return media(exports / project_id / f"{token}.{fmt}", exports / project_id,
                     f"edit-{token[:8]}.{fmt}")

    def unique_dialogue(project, query):
        # 只有一个命中镜头时，排序不可能改变选择。保留同镜头的全部发言范围。
        rows = []
        add_dialogue(rows, project.videos, query)
        if len(rows) == 1 or any(r["shot_id"] is None for r in rows):
            for row in rows:
                row["auto_select"] = True
            return rows
        return []

    def candidates(project, query, provider=None):
        rows = search(project, {"query": query, "top_k": 10000}, provider)["results"]
        add_dialogue(rows, project.videos, query)
        for row in rows:
            video = next((item for item in project.videos if item.video_id == row.get("video_id")), None)
            if video:
                row["source_hint"] = video.metadata.get("original_filename", "")
            row["auto_select"] = confident(row, query, SCENES)
        return rows

    @app.get("/projects/{project_id}/candidates")
    def find_shots(project_id: str, q: str):
        if not q.strip():
            raise HTTPException(422, "请输入检索内容")
        with lock:
            project = load_project(project_id)
            rows = unique_dialogue(project, q.strip()) or candidates(project, q.strip())
            if rows and rows[0].get("cue"):
                return [row for row in rows if row.get("cue")][:10]
            # 弱匹配仅供人工浏览，保留原有多模态排序，不能据此自动选段。
            return rows[:10]

    def request_or_404(project, request_id):
        record = project.planning_requests.get(request_id)
        if not record:
            raise HTTPException(404, "当前项目没有这条剪辑请求")
        return record

    @app.post("/projects/{project_id}/requests", status_code=201)
    def request_assistance(project_id: str, body: planner.Instruction):
        with lock:
            project = load_project(project_id)
            try:
                record = planner.new_request(project, body)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            project.planning_requests[record["id"]] = record
            store.save(project)
            return record

    @app.get("/projects/{project_id}/requests/{request_id}")
    def request_details(project_id: str, request_id: str):
        project = load_project(project_id)
        record = request_or_404(project, request_id)
        try:
            result = {"request": record, "context": planner.context(project, record)}
            if record["status"] == "ready":
                result["script"] = make_script(project, Plan(**record["plan"])).to_dict()
            return result
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/projects/{project_id}/requests/{request_id}/reply")
    def answer_request(project_id: str, request_id: str, reply: planner.Draft | planner.Clarify):
        with lock:
            project = load_project(project_id)
            record = request_or_404(project, request_id)
            if record["status"] != "pending":
                raise HTTPException(409, "这条请求已处理，请新建请求")
            try:
                planner.complete_request(project, record, reply, {
                    "parser": "chat_assisted", "generated_at": utc_now(),
                })
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            store.save(project)
            return record

    @app.post("/projects/{project_id}/plan")
    def propose(project_id: str, body: planner.Instruction):
        project = load_project(project_id)
        try:
            use_model = instruction_provider is not None and not re.search(r"\d(?:[:：]|分|小时|秒?到|秒?至)", body.instruction)
            if use_model:
                record = planner.new_request(project, body)
                with lock:
                    clip = build_clip_provider()
                    model_context = planner.context(project, record, lambda q: candidates(project, q, clip))
                del clip
                response = planner.generate(project, record, instruction_provider, model_context)
                if response:
                    if response["status"] == "clarify":
                        raise HTTPException(422, response["question"])
                    with lock:
                        latest = load_project(project_id)
                        planner.check_revision(latest, record)
                        latest.planning_requests[record["id"]] = record
                        script = make_script(latest, Plan(**record["plan"]))
                        store.save(latest)
                        return script.to_dict()
            provider = None

            def lookup(query):
                nonlocal provider
                direct = unique_dialogue(project, query)
                if direct:
                    return direct
                if provider is None:
                    provider = build_clip_provider()
                return candidates(project, query, provider)

            with lock:
                plan = parse_instruction(project, body.instruction, lookup)
            del provider
            script = make_script(project, plan)
            if use_model:
                script.metadata["fallback"] = "模型调用或校验失败，已切换到本地规则"
            return script.to_dict()
        except ValidationError as exc:
            raise HTTPException(422, "请检查时长、转场和分辨率，支持 480p、720p、1080p") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/projects/{project_id}/timeline/inspect")
    def inspect(project_id: str, plan: Plan):
        with lock:
            try:
                return make_script(load_project(project_id), plan).to_dict()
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
            script.metadata["output"] = render_timeline(snapshot, script, exports)
            with lock:
                project = load_project(project_id)
                script.version = len(project.edit_scripts) + 1
                return persist(project, script)

        try:
            snapshot = load_project(project_id)
            script = make_script(snapshot, plan)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        task = queue.submit(f"export:{project_id}", run)
        return {"task_id": task.task_id}
