"""镜头检索。

阶段 2 优先使用 CLIP 文本/图像向量融合。没有可用 CLIP 索引时，保留可解释
的词法降级策略，确保已有 API 和阶段 0/1 结果仍然可用。
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, OrderedDict
from pathlib import Path

from backend.app.domain.models import Project, Shot
from backend.app.services.clip_embedding import EmbeddingProvider
from backend.app.services.index_pipeline import load_faiss_index, validate_clip_index_bundle
from backend.app.services.studio_plan import SCENES, visual_prompt
from backend.app.services.visual_evidence import scene_checks, verify_images
from backend.app.services.video_type import retrieval_weights


_CLIP_BUNDLE_CACHE: OrderedDict[tuple, tuple[dict, object, object]] = OrderedDict()
_CLIP_BUNDLE_CACHE_LIMIT = 16
_CLIP_BUNDLE_CACHE_LOCK = threading.RLock()
_CLIP_BUNDLE_CACHE_STATS = {
    "hits": 0,
    "misses": 0,
    "loads": 0,
    "evictions": 0,
    "invalidations": 0,
}


def clear_clip_index_cache(*, reset_stats: bool = False) -> None:
    """清空进程内的向量索引缓存，供任务切换和测试使用。"""

    with _CLIP_BUNDLE_CACHE_LOCK:
        _CLIP_BUNDLE_CACHE.clear()
        if reset_stats:
            for key in _CLIP_BUNDLE_CACHE_STATS:
                _CLIP_BUNDLE_CACHE_STATS[key] = 0


def clip_index_cache_stats() -> dict[str, int]:
    """返回检索索引缓存的运行统计，便于长任务验收和故障定位。"""

    with _CLIP_BUNDLE_CACHE_LOCK:
        return {
            **_CLIP_BUNDLE_CACHE_STATS,
            "entries": len(_CLIP_BUNDLE_CACHE),
            "limit": _CLIP_BUNDLE_CACHE_LIMIT,
        }


def _path_signature(path: str | Path) -> tuple:
    target = _read_path(path)
    stat = target.stat()
    return str(target), stat.st_size, stat.st_mtime_ns


def _load_clip_bundle(metadata_path: str | Path, image_index_path: str | Path,
                      text_index_path: str | Path) -> tuple[dict, object, object]:
    signature = (_path_signature(metadata_path), _path_signature(image_index_path),
                 _path_signature(text_index_path))
    with _CLIP_BUNDLE_CACHE_LOCK:
        cached = _CLIP_BUNDLE_CACHE.get(signature)
        if cached is not None:
            _CLIP_BUNDLE_CACHE_STATS["hits"] += 1
            _CLIP_BUNDLE_CACHE.move_to_end(signature)
            return cached
        _CLIP_BUNDLE_CACHE_STATS["misses"] += 1
        # 同一组路径发生替换时，立即删除旧 bundle，避免旧对象一直占用内存。
        path_names = tuple(item[0] for item in signature)
        for old_signature in list(_CLIP_BUNDLE_CACHE):
            if tuple(item[0] for item in old_signature) == path_names:
                _CLIP_BUNDLE_CACHE.pop(old_signature, None)
                _CLIP_BUNDLE_CACHE_STATS["invalidations"] += 1
        metadata_file = _read_path(metadata_path)
        image_file = _read_path(image_index_path)
        text_file = _read_path(text_index_path)
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        image_index = load_faiss_index(image_file)
        text_index = load_faiss_index(text_file)
        validate_clip_index_bundle(metadata, image_index, text_index, image_file, text_file)
        bundle = (metadata, image_index, text_index)
        _CLIP_BUNDLE_CACHE_STATS["loads"] += 1
        _CLIP_BUNDLE_CACHE[signature] = bundle
        _CLIP_BUNDLE_CACHE.move_to_end(signature)
        while len(_CLIP_BUNDLE_CACHE) > _CLIP_BUNDLE_CACHE_LIMIT:
            _CLIP_BUNDLE_CACHE.popitem(last=False)
            _CLIP_BUNDLE_CACHE_STATS["evictions"] += 1
        return bundle


def _tokens(text: str) -> set[str]:
    text = re.sub(r"[的了着是和有在上下里一这那个]", " ", text.lower())
    words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text))
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        words.update(chunk[index : index + 2] for index in range(len(chunk) - 1))
    return words


def _score(query: str, shot: Shot, weights=None) -> float:
    """以连续词组为主。允许短修饰语，但不能横跨字幕和画面描述。"""
    query = query.lower().strip()
    tokens = _tokens(query)
    if not tokens:
        return 0.0
    weights = weights or {token: 1 for token in tokens}
    total = sum(weights.values())
    best = 0.0
    for field in (shot.transcript, shot.description):
        if not field or "具体主体和动作需要视觉模型复核" in field:
            continue
        content = field.lower()
        if len(query) >= 2 and query in content:
            return 1.0
        if 4 <= len(query) <= 12 and re.fullmatch("[一-鿿]+", query):
            if any(query[:i] in content and re.search(query[:i] + "[一-鿿]{1,3}" + query[i:], content)
                   for i in range(2, len(query)-1)):
                best = 0.98
        matches = _tokens(content) & tokens
        best = max(best, 0.94 * sum(weights[t] for t in matches) / total)
    return round(best, 6)


def _query_weights(query, shots):
    tokens = _tokens(query)
    df = Counter()
    for shot in shots:
        df.update(tokens & _tokens(f"{shot.description or ''} {shot.transcript or ''}"))
    return {t: (4 if t.isascii() else 2 if len(t) > 1 else 1) *
            (1 + math.log((1 + len(shots))/(1 + df[t]))) if df[t] else 0.25
            for t in tokens}


def _rank(rows, has_prompt):
    # 图文、文文余弦值的基线不同。各自按本次候选范围缩放，近常数列回到中性值。
    def calibrate(field):
        values = [r[field] for r in rows if r[field] is not None]
        lo, hi = (min(values), max(values)) if values else (0, 0)
        return lambda v: 0.5 if v is None else 0.5 + (v - (hi + lo) / 2) / max(hi - lo, 0.025)

    image = calibrate("image_score")
    text = calibrate("text_score")
    for row in rows:
        weights = row["weights"]
        visual = image(row["image_score"])
        semantic = weights["image"] * visual + weights["text"] * text(row["text_score"])
        if has_prompt:
            semantic = 0.65 * visual + 0.35 * semantic
        lexical = row["lexical_score"]
        row["semantic_score"] = round(semantic, 6)
        # 短语命中后仍保留语义分以拆开并列名次。
        score = (0.85 * lexical + 0.15 * semantic if lexical >= 0.98
                 else 0.72 * lexical + 0.28 * semantic)
        # 两路向量均近似完全匹配时，保留绝对相似度下限，避免候选集缩放抹掉证据。
        agreement = min(row["image_score"] or 0, row["text_score"] or 0) if lexical else 0
        row["score"] = round(min(1, max(score, agreement)), 6)
    rows.sort(key=lambda r: (-r["score"], r["video_id"], r["shot_id"]))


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

    prompt = visual_prompt(query)
    terms, contrasts = [], []
    if prompt and any("具体主体和动作需要视觉模型复核" in (s.description or "")
                      for v in project.videos for s in v.shots):
        terms, contrasts = scene_checks(query, SCENES)
    probes = list(dict.fromkeys(terms + contrasts))
    prompts = [query, prompt] if prompt else [query]
    for word in probes:
        if "a photo of " + word not in prompts:
            prompts.append("a photo of " + word)
    vectors = embedding_provider.encode_texts(prompts)
    query_vectors = vectors[:1]
    image_vectors = vectors[1:] if prompt else query_vectors
    weights_by_token = _query_weights(query, [s for v in project.videos for s in v.shots])
    if vectors.shape[0] != len(prompts):
        raise ValueError("CLIP 查询向量数量不正确")
    rows = []
    for video in project.videos:
        # 分块视觉分析的最后一批尚未落盘时，已有旧索引不代表当前完整镜头集。
        # 直接跳过该视频的向量检索，外层 search_project 会使用词法降级。
        if video.metadata.get("clip_status") == "pending_flush":
            continue
        current_type = video.metadata.get("video_type", "oral")
        if video_type and current_type != video_type:
            continue
        index_metadata_path = video.metadata.get("clip_index_metadata_path")
        image_index_path = video.metadata.get("clip_image_index_path")
        text_index_path = video.metadata.get("clip_text_index_path")
        if not index_metadata_path or not image_index_path or not text_index_path:
            continue
        try:
            metadata, image_index, text_index = _load_clip_bundle(
                index_metadata_path, image_index_path, text_index_path,
            )
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        image_scores, image_rows = image_index.search(image_vectors.astype("float32"), image_index.ntotal)
        text_scores, text_rows = text_index.search(query_vectors.astype("float32"), text_index.ntotal)
        probe_results = {}
        for word in probes:
            pos = prompts.index("a photo of " + word) - 1
            probe_results[word] = dict(zip(image_rows[pos].tolist(), image_scores[pos].tolist()))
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
            if video.metadata.get("clip_text_stale"):
                text_score = None
            clip_score = (weights["text"] * text_score + weights["image"] * image_score
                          if text_score is not None else image_score)
            lexical_score = _score(query, shot, weights_by_token)
            rows.append(
                {
                    "video_id": video.video_id,
                    "shot_id": shot.shot_id,
                    **({"_probes": {w: round(results[row], 6) for w, results in probe_results.items()}}
                       if probes else {}),
                    "clip_score": round(float(clip_score), 6),
                    "lexical_score": round(float(lexical_score), 6),
                    "text_score": round(text_score, 6) if text_score is not None else None,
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
    verify_images(rows, terms, contrasts)
    # 缺失索引的素材仍可凭字幕或描述命中。
    indexed = {(r["video_id"], r["shot_id"]) for r in rows}
    if rows:
        for video in project.videos:
            category = video.metadata.get("video_type", "oral")
            if video_type and category != video_type:
                continue
            for shot in video.shots:
                if (video.video_id, shot.shot_id) in indexed:
                    continue
                score = _score(query, shot, weights_by_token)
                if score:
                    rows.append(dict(video_id=video.video_id, shot_id=shot.shot_id,
                                     start_seconds=shot.start_seconds, end_seconds=shot.end_seconds,
                                     description=shot.description, transcript=shot.transcript,
                                     representative_frame=shot.representative_frame, video_type=category,
                                     weights=retrieval_weights(category), strategy="lexical_fallback",
                                     lexical_score=score, text_score=None, image_score=None, clip_score=None))
    _rank(rows, bool(prompt))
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
    weights_by_token = _query_weights(query, [s for v in project.videos for s in v.shots])
    for video in project.videos:
        if video_type and video.metadata.get("video_type") != video_type:
            continue
        for shot in video.shots:
            score = _score(query, shot, weights_by_token)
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
