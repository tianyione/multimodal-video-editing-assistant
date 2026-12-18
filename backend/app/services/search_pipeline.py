"""镜头文本检索的开发期降级实现。

正式方案使用文本向量与 CLIP 图像向量融合。当前环境没有接入 CLIP 时，
这里使用镜头描述、转写文本和查询词重叠，返回可解释的 lexical_fallback 结果。
"""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Iterable

from backend.app.domain.models import Project, Shot, Video


def _tokens(text: str) -> set[str]:
    text = text.lower().strip()
    words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text))
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        words.update(chunk[index : index + 2] for index in range(len(chunk) - 1))
    return words


def _score(query: str, shot: Shot, video_type: str | None = None) -> float:
    content = " ".join(item for item in [shot.description, shot.transcript] if item)
    if not content:
        return 0.0
    query_lower = query.lower().strip()
    content_lower = content.lower()
    exact = 1.0 if query_lower and query_lower in content_lower else 0.0
    query_tokens = _tokens(query)
    content_tokens = _tokens(content)
    overlap = len(query_tokens & content_tokens) / max(1, len(query_tokens))
    if video_type == "scenery":
        # 开发期没有 CLIP 时，风景类优先使用画面描述。
        description_overlap = len(query_tokens & _tokens(shot.description or "")) / max(1, len(query_tokens))
        return round(min(1.0, 0.65 * description_overlap + 0.25 * overlap + 0.10 * exact), 6)
    # 口播和访谈优先使用转写文本，文本为空时退回画面描述。
    transcript_overlap = len(query_tokens & _tokens(shot.transcript or "")) / max(1, len(query_tokens))
    return round(min(1.0, 0.65 * transcript_overlap + 0.25 * overlap + 0.10 * exact), 6)


def search_project(project: Project, query: str, top_k: int = 5, video_type: str | None = None) -> dict:
    rows = []
    for video in project.videos:
        if video_type and video.metadata.get("video_type") != video_type:
            continue
        for shot in video.shots:
            current_type = video.metadata.get("video_type")
            score = _score(query, shot, current_type)
            if score <= 0:
                continue
            rows.append(
                {
                    "video_id": video.video_id,
                    "shot_id": shot.shot_id,
                    "score": score,
                    "start_seconds": shot.start_seconds,
                    "end_seconds": shot.end_seconds,
                    "representative_frame": shot.representative_frame,
                    "description": shot.description,
                    "transcript": shot.transcript,
                    "strategy": "lexical_fallback",
                }
            )
    rows.sort(key=lambda item: (-item["score"], item["video_id"], item["shot_id"]))
    return {
        "query": query,
        "strategy": "lexical_fallback",
        "weight_policy": {"oral": {"text": 0.7, "image": 0.3}, "interview": {"text": 0.7, "image": 0.3}, "scenery": {"text": 0.3, "image": 0.7}},
        "results": rows[: max(1, top_k)],
    }
