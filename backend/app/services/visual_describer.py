"""视觉描述能力的可替换实现。

云端视觉服务尚未配置时，系统使用一个可审计的本地规则替代器。它只根据
图像统计量生成低置信度的构图提示，不声称理解了图像中的具体人物或事件。
正式实验应替换为已记录模型、版本和调用日期的云端适配器。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class VisualDescription:
    frame_path: str
    text: str
    provider: str
    confidence: float


def _tone(hue: float, saturation: float, brightness: float) -> str:
    if saturation < 35:
        return "低饱和灰度"
    if brightness < 75:
        return "偏暗"
    if hue < 15 or hue >= 165:
        return "暖红色"
    if hue < 40:
        return "暖黄色"
    if hue < 85:
        return "绿色"
    if hue < 130:
        return "蓝色"
    return "紫色"


def _composition(edge_density: float, brightness: float) -> str:
    if edge_density < 0.035:
        return "大面积平滑背景"
    if edge_density > 0.16:
        return "细节较多的复杂画面"
    if brightness < 80:
        return "暗部较多的画面"
    return "中等细节的连续画面"


class RuleBasedVisualDescriber:
    """开发期本地替代器，输出可追溯且低置信度的描述。"""

    provider = "local_rule_fallback"
    status = "local_fallback"

    def describe(self, frame_paths: Sequence[str | Path]) -> list[VisualDescription]:
        results: list[VisualDescription] = []
        for frame_path in frame_paths:
            path = Path(frame_path)
            encoded = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hue = float(np.mean(hsv[:, :, 0]))
            saturation = float(np.mean(hsv[:, :, 1]))
            brightness = float(np.mean(hsv[:, :, 2]))
            edges = cv2.Canny(gray, 80, 160)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size)
            text = (
                f"{_tone(hue, saturation, brightness)}画面，"
                f"{_composition(edge_density, brightness)}。"
                "具体主体和动作需要视觉模型复核。"
            )
            results.append(
                VisualDescription(
                    frame_path=str(path),
                    text=text,
                    provider=self.provider,
                    confidence=0.15,
                )
            )
        return results


def build_visual_describer() -> RuleBasedVisualDescriber:
    """构造当前可用的视觉描述器。

    `VIDEO_ASSISTANT_VISUAL_PROVIDER=cloud` 只表示调用方准备接入云端，
    当前代码仍拒绝伪装成已接通的云端服务。
    """

    provider = os.getenv("VIDEO_ASSISTANT_VISUAL_PROVIDER", "local_fallback").lower()
    if provider == "cloud":
        raise RuntimeError("云端视觉接口尚未配置，当前请使用 local_fallback")
    return RuleBasedVisualDescriber()
