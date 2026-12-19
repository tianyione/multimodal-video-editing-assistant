"""镜头检索。

阶段 2 优先使用 CLIP 文本/图像向量融合。没有可用 CLIP 索引时，保留可解释
的词法降级策略，确保已有 API 和阶段 0/1 结果仍然可用。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.clip_embedding import EmbeddingProvider
from backend.app.services.index_pipeline import load_faiss_index
from backend.app.services.video_type import retrieval_weights


def _tokens(text: str) -> set[str]:
    text = text.lower().strip()
    words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text))
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        words.update(chunk[index : index + 2] for index in range(len(chunk) - 1))
    return words


def _ordered_chinese_match(query: str, content: str) -> bool:
    """允许描述在查询词之间插入修饰词，但保持中文主体顺序。"""

    characters = [char for char in query if "\u4e00" <= char <= "\u9fff"]
    if len(characters) < 4:
        return False
    position = -1
    for char in characters:
        position = content.find(char, position + 1)
        if position < 0:
            return False
    return True


def _score(query: str, shot: Shot, video_type: str | None = None) -> float:
    content = " ".join(item for item in [shot.description, shot.transcript] if item)
    if not content:
        return 0.0
    query_lower = query.lower().strip()
    content_lower = content.lower()
    exact = 1.0 if query_lower and query_lower in content_lower else 0.0
    strong_phrase = bool(exact or _ordered_chinese_match(query_lower, content_lower))
    low_information_description = "具体主体和动作需要视觉模型复核" in (shot.description or "")
    query_tokens = _tokens(query)
    content_tokens = _tokens(content)
    overlap = len(query_tokens & content_tokens) / max(1, len(query_tokens))
    if video_type == "scenery":
        # 开发期没有 CLIP 时，风景类优先使用画面描述。
        description_overlap = 0.0 if low_information_description else len(query_tokens & _tokens(shot.description or "")) / max(1, len(query_tokens))
        score = 0.65 * description_overlap + 0.25 * overlap + 0.10 * exact
    else:
        # 口播和访谈优先使用转写文本，文本为空时退回画面描述。
        transcript_tokens = _tokens(shot.transcript or "")
        description_tokens = _tokens(shot.description or "")
        primary_overlap = len(query_tokens & transcript_tokens) / max(1, len(query_tokens))
        if not transcript_tokens:
            primary_overlap = len(query_tokens & description_tokens) / max(1, len(query_tokens))
        score = 0.65 * primary_overlap + 0.25 * overlap + 0.10 * exact
    # 人工复核描述中的完整多字短语是高置信度证据。提高其下限，避免
    # 无关镜头的 CLIP 偶然高分压过明确的文本命中。单字查询不触发该规则。
    if strong_phrase and len(query_lower) >= 2:
        score = max(score, 0.98)
    return round(min(1.0, score), 6)


def search_project(
    project: Project,
    query: str,
    top_k: int = 5,
    video_type: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> dict:
    if embedding_provider is not None:
        clip_result = search_project_clip(project, query, embedding_provider, top_k, video_type)
        if clip_result["results"]:
            return clip_result
    return search_project_lexical(project, query, top_k, video_type)


def search_project_clip(
    project: Project,
    query: str,
    embedding_provider: EmbeddingProvider,
    top_k: int = 5,
    video_type: str | None = None,
) -> dict:
    """使用已经落盘的 CLIP 图像/文本索引执行融合检索。"""

    query_vectors = embedding_provider.encode_texts([query])
    if query_vectors.shape[0] != 1:
        raise ValueError("CLIP 查询向量数量不正确")
    rows = []
    for video in project.videos:
        current_type = video.metadata.get("video_type", "oral")
        if video_type and current_type != video_type:
            continue
        index_metadata_path = video.metadata.get("clip_index_metadata_path")
        image_index_path = video.metadata.get("clip_image_index_path")
        text_index_path = video.metadata.get("clip_text_index_path")
        if not index_metadata_path or not image_index_path or not text_index_path:
            continue
        try:
            metadata = json.loads(_read_path(index_metadata_path).read_text(encoding="utf-8"))
            image_index = load_faiss_index(_read_path(image_index_path))
            text_index = load_faiss_index(_read_path(text_index_path))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if image_index.ntotal != text_index.ntotal:
            continue
        image_scores, image_rows = image_index.search(query_vectors.astype("float32"), image_index.ntotal)
        text_scores, text_rows = text_index.search(query_vectors.astype("float32"), text_index.ntotal)
        image_by_row = {
            int(row): float(score)
            for row, score in zip(image_rows[0].tolist(), image_scores[0].tolist())
            if row >= 0
        }
        text_by_row = {
            int(row): float(score)
            for row, score in zip(text_rows[0].tolist(), text_scores[0].tolist())
            if row >= 0
        }
        weights = retrieval_weights(current_type)
        record_ids = list(metadata.get("record_ids") or [])
        shot_by_id = {shot.shot_id: shot for shot in video.shots}
        for row in range(image_index.ntotal):
            shot_id = record_ids[row] if row < len(record_ids) else f"shot_{row + 1:04d}"
            shot = shot_by_id.get(shot_id)
            if shot is None:
                continue
            image_score = image_by_row.get(row, 0.0)
            text_score = text_by_row.get(row, 0.0)
            clip_score = weights["text"] * text_score + weights["image"] * image_score
            lexical_score = _score(query, shot, current_type)
            # 中文查询在当前本地 CLIP 权重下可能出现语义分数偏置。
            # 有明确字幕或画面描述命中时，用可解释的文本相关性做轻量重排。
            if lexical_score >= 0.98:
                fused_score = 1.0
            elif lexical_score >= 0.7:
                fused_score = 0.80 * lexical_score + 0.20 * clip_score
            elif lexical_score > 0:
                # 部分词法证据只作为正向增益，避免低词法分数把已有的
                # CLIP 语义分数压低，导致改写查询的相关镜头后移。
                fused_score = min(1.0, clip_score + 0.25 * lexical_score)
            else:
                fused_score = clip_score
            rows.append(
                {
                    "video_id": video.video_id,
                    "shot_id": shot.shot_id,
                    "score": round(float(fused_score), 6),
                    "clip_score": round(float(clip_score), 6),
                    "lexical_score": round(float(lexical_score), 6),
                    "text_score": round(text_score, 6),
                    "image_score": round(image_score, 6),
                    "start_seconds": shot.start_seconds,
                    "end_seconds": shot.end_seconds,
                    "representative_frame": shot.representative_frame,
                    "description": shot.description,
                    "transcript": shot.transcript,
                    "video_type": current_type,
                    "weights": weights,
                    "strategy": "clip_fused_lexical_rerank",
                }
            )
    rows.sort(key=lambda item: (-item["score"], item["video_id"], item["shot_id"]))
    return {
        "query": query,
        "strategy": "clip_fused_lexical_rerank",
        "weight_policy": {
            label: retrieval_weights(label)
            for label in ("oral", "interview", "scenery")
        },
        "provider": embedding_provider.metadata,
        "results": rows[: max(1, top_k)],
    }


def search_project_lexical(project: Project, query: str, top_k: int = 5, video_type: str | None = None) -> dict:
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
        "weight_policy": {
            label: retrieval_weights(label)
            for label in ("oral", "interview", "scenery")
        },
        "results": rows[: max(1, top_k)],
    }


def _read_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path.cwd() / path

