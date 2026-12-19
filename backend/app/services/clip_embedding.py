"""CLIP 跨模态向量能力。

正式检索使用 OpenCLIP 生成图像向量和文本向量。模型采用延迟加载，避免
仅运行镜头切分或单元测试时下载权重。当前实现只依赖能力接口，模型名称、
预训练权重和设备通过参数或环境变量记录。
"""

from __future__ import annotations

import importlib.metadata
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


class EmbeddingUnavailableError(RuntimeError):
    """CLIP 依赖、权重或运行设备暂时不可用。"""


class EmbeddingProvider(Protocol):
    """图像和文本共用同一向量空间的能力接口。"""

    @property
    def metadata(self) -> dict:
        ...

    def encode_images(self, frame_paths: Sequence[str | Path]) -> np.ndarray:
        ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        ...


@dataclass
class ClipEmbeddingProvider:
    """OpenCLIP 的 CPU/GPU 适配器。

    构造对象时不加载模型，第一次编码时才加载模型和预处理器。这样可以在
    未启用 CLIP 的开发环境中继续运行已有感知链路。
    """

    model_name: str = "ViT-B-32-quickgelu"
    pretrained: str = "openai"
    device: str | None = None
    batch_size: int = 8
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        self.device = self.device or os.getenv("VIDEO_ASSISTANT_CLIP_DEVICE", "cpu")
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._dimension: int | None = None
        self._library_version = importlib.metadata.version("open-clip-torch") if _package_available("open-clip-torch") else "uninstalled"

    @property
    def metadata(self) -> dict:
        return {
            "provider": "open_clip",
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "checkpoint_path": self.checkpoint_path,
            "offline": os.getenv("VIDEO_ASSISTANT_CLIP_OFFLINE", "0") == "1",
            "library": "open-clip-torch",
            "library_version": self._library_version,
            "device": self.device,
            "dimension": self._dimension,
            "normalized": True,
        }

    def encode_images(self, frame_paths: Sequence[str | Path]) -> np.ndarray:
        self._ensure_loaded()
        from PIL import Image
        import torch

        images = []
        for frame_path in frame_paths:
            path = Path(frame_path)
            try:
                with Image.open(path) as image:
                    images.append(self._preprocess(image.convert("RGB")))
            except (OSError, ValueError) as exc:
                raise EmbeddingUnavailableError(f"无法读取代表帧：{path}") from exc
        if not images:
            return np.empty((0, self._dimension or 0), dtype="float32")
        return self._encode_batches(images, encode_kind="image", torch_module=torch)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        import torch

        values = [str(text or "").strip() for text in texts]
        if not values:
            return np.empty((0, self._dimension or 0), dtype="float32")
        batches = []
        for start in range(0, len(values), self.batch_size):
            batch = self._tokenizer(values[start : start + self.batch_size]).to(self.device)
            with torch.no_grad():
                vectors = self._model.encode_text(batch)
            batches.append(_normalize_vectors(vectors.detach().float().cpu().numpy()))
        return np.vstack(batches).astype("float32")

    def _encode_batches(self, images: list, *, encode_kind: str, torch_module) -> np.ndarray:
        vectors = []
        for start in range(0, len(images), self.batch_size):
            batch = torch_module.stack(images[start : start + self.batch_size]).to(self.device)
            with torch_module.no_grad():
                if encode_kind == "image":
                    current = self._model.encode_image(batch)
                else:
                    current = self._model.encode_text(batch)
            vectors.append(_normalize_vectors(current.detach().float().cpu().numpy()))
        return np.vstack(vectors).astype("float32")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        offline = os.getenv("VIDEO_ASSISTANT_CLIP_OFFLINE", "0") == "1"
        checkpoint = Path(self.checkpoint_path).expanduser() if self.checkpoint_path else None
        if checkpoint is not None and not checkpoint.is_file():
            raise EmbeddingUnavailableError(f"CLIP 本地权重不存在：{checkpoint}")
        if offline and checkpoint is None:
            raise EmbeddingUnavailableError(
                "CLIP 已启用离线模式，但未设置 VIDEO_ASSISTANT_CLIP_CHECKPOINT。"
                "为避免评测时自动下载权重，请提供本地权重路径后再运行。"
            )
        try:
            import open_clip

            pretrained = str(checkpoint) if checkpoint is not None else self.pretrained
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=pretrained,
                device=self.device,
            )
            self._model.eval()
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
            self._dimension = int(self._model.visual.output_dim)
        except Exception as exc:  # 模型下载、设备和依赖错误都要显式落盘
            raise EmbeddingUnavailableError(
                f"OpenCLIP 无法加载模型 {self.model_name}/{self.pretrained}：{exc}"
            ) from exc


def _package_available(name: str) -> bool:
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype="float32")
    if values.ndim != 2:
        raise ValueError(f"向量必须是二维数组，实际形状为 {values.shape}")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, np.maximum(norms, 1e-12), out=np.zeros_like(values), where=norms > 0)


def build_clip_provider() -> ClipEmbeddingProvider:
    """根据环境变量构造 CLIP 提供器，模型仍在第一次编码时加载。"""

    return ClipEmbeddingProvider(
        model_name=os.getenv("VIDEO_ASSISTANT_CLIP_MODEL", "ViT-B-32-quickgelu"),
        pretrained=os.getenv("VIDEO_ASSISTANT_CLIP_PRETRAINED", "openai"),
        device=os.getenv("VIDEO_ASSISTANT_CLIP_DEVICE", "cpu"),
        batch_size=max(1, int(os.getenv("VIDEO_ASSISTANT_CLIP_BATCH_SIZE", "8"))),
        checkpoint_path=os.getenv("VIDEO_ASSISTANT_CLIP_CHECKPOINT") or None,
    )

