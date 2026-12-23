"""颜色直方图冒烟索引和 CLIP 跨模态索引。

颜色直方图接口继续用于阶段 0/1 的工程复核。阶段 2 新增图像索引、文本索引
和可追溯的索引元数据，二者使用不同文件名，避免旧结果被覆盖。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

import cv2
import faiss
import numpy as np

from backend.app.services.clip_embedding import EmbeddingProvider


def color_histogram(frame_path: str | Path, bins: int = 16) -> np.ndarray:
    encoded = np.fromfile(str(frame_path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(frame_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).reshape(1, -1)
    histogram = histogram.astype("float32")
    cv2.normalize(histogram, histogram)
    return histogram


def build_faiss_index(frame_paths: list[str | Path], index_path: str | Path) -> Path:
    vectors = np.vstack([color_histogram(path) for path in frame_paths]).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    target = Path(index_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # FAISS 的 Windows 文件接口对中文路径兼容性不足，使用序列化字节绕过路径编码问题。
    serialized = faiss.serialize_index(index)
    target.write_bytes(serialized.tobytes())
    return target


def image_batches(provider, frame_paths):
    """在预处理图片前切批，限制内存中的浮点图像张量数量。"""
    size = min(8, max(1, getattr(provider, "batch_size", 8)))
    batches = [provider.encode_images(frame_paths[i:i+size]) for i in range(0,len(frame_paths),size)]
    return _normalise_for_faiss(np.vstack(batches))


def build_clip_indices(
    frame_paths: Sequence[str | Path],
    text_records: Sequence[str],
    output_dir: str | Path,
    embedding_provider: EmbeddingProvider,
    record_ids: Sequence[str] | None = None,
) -> dict:
    """为同一批镜头建立图像和文本内积索引。

    向量在写入前统一归一化，因此 FAISS 内积等价于余弦相似度。文本记录与
    代表帧按位置对应，空文本仍保留索引行，检索时该行的文本分数为零。
    """

    if len(frame_paths) != len(text_records):
        raise ValueError("代表帧数量必须与文本记录数量一致")
    if not frame_paths:
        raise ValueError("至少需要一个代表帧")
    ids = list(record_ids or [str(index) for index in range(len(frame_paths))])
    if len(ids) != len(frame_paths):
        raise ValueError("record_ids 数量必须与代表帧数量一致")

    image_vectors = image_batches(embedding_provider, frame_paths)
    text_vectors = _normalise_for_faiss(embedding_provider.encode_texts(text_records))
    if image_vectors.shape != text_vectors.shape:
        raise ValueError(f"图像和文本向量形状不一致：{image_vectors.shape} / {text_vectors.shape}")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    image_path = _write_index(image_vectors, target_dir / "clip_image.faiss")
    text_path = _write_index(text_vectors, target_dir / "clip_text.faiss")
    metadata = {
        "schema_version": "clip-index-0.1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": embedding_provider.metadata,
        "metric": "inner_product",
        "normalized": True,
        "dimension": int(image_vectors.shape[1]),
        "item_count": int(image_vectors.shape[0]),
        "record_ids": ids,
        "image_index": image_path.name,
        "text_index": text_path.name,
    }
    metadata_path = target_dir / "clip_index_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "image_index_path": str(image_path),
        "text_index_path": str(text_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
    }


def load_faiss_index(index_path: str | Path):
    """读取 Windows 中文路径下的 FAISS 索引。"""

    serialized = np.fromfile(str(index_path), dtype="uint8")
    if serialized.size == 0:
        raise ValueError(f"FAISS 索引为空：{index_path}")
    return faiss.deserialize_index(serialized)


def search_faiss_index(index_path: str | Path, query_vector: np.ndarray, top_k: int | None = None) -> list[dict]:
    """返回按分数降序排列的 FAISS 结果。"""

    index = load_faiss_index(index_path)
    query = _normalise_for_faiss(np.asarray(query_vector, dtype="float32"))
    if query.shape[0] != 1:
        raise ValueError("query_vector 必须只包含一个查询向量")
    limit = index.ntotal if top_k is None else min(max(1, int(top_k)), index.ntotal)
    scores, rows = index.search(query, limit)
    return [
        {"row": int(row), "score": float(score)}
        for row, score in zip(rows[0].tolist(), scores[0].tolist())
        if row >= 0
    ]


def _write_index(vectors: np.ndarray, target: Path) -> Path:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    serialized = faiss.serialize_index(index)
    target.write_bytes(serialized.tobytes())
    return target


def _normalise_for_faiss(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype="float32")
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"向量必须是非空二维数组，实际形状为 {values.shape}")
    faiss.normalize_L2(values)
    return values

