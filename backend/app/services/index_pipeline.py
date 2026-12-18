"""FAISS 缓存冒烟测试。

正式版本应替换这里的颜色直方图为 CLIP 向量。当前颜色直方图只验证索引落盘和读取链路。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import faiss
import numpy as np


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

