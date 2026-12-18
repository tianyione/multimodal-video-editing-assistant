"""视频类型的轻量启发式判定。

它用于把自适应检索权重的入口接通。当前没有训练分类器，结果必须标记为
heuristic，后续可以替换为标注数据训练或验证过的轻量分类模型。
"""

from __future__ import annotations


RETRIEVAL_WEIGHTS = {
    "oral": {"text": 0.7, "image": 0.3},
    "interview": {"text": 0.7, "image": 0.3},
    "scenery": {"text": 0.3, "image": 0.7},
}


def classify_video_type(*, has_audio: bool, descriptions: list[str] | None = None, transcript: str = "") -> dict:
    if not has_audio:
        return {"label": "scenery", "confidence": 0.9, "method": "heuristic_no_audio"}
    text = " ".join((descriptions or []) + [transcript]).lower()
    interview_terms = ("interview", "candidate", "office", "reporter", "面试", "采访", "对话", "访谈")
    if any(term in text for term in interview_terms):
        return {"label": "interview", "confidence": 0.65, "method": "heuristic_keyword"}
    return {"label": "oral", "confidence": 0.45, "method": "heuristic_audio_default"}


def retrieval_weights(video_type: str | None) -> dict[str, float]:
    """返回当前视频类型对应的文本和图像融合权重。"""

    return dict(RETRIEVAL_WEIGHTS.get(video_type or "oral", RETRIEVAL_WEIGHTS["oral"]))
