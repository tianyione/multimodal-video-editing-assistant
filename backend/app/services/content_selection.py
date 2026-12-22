"""工作台自动选段。对白由原片字幕定位，视觉候选额外检查绝对证据。"""

import re

import cv2
import numpy as np

from backend.app.services.index_pipeline import load_faiss_index


def normalize_topic(text):
    return re.sub(r"端阳节|端午节", "端午", text.casefold().strip())


def _continues(a, b):
    text = a.text.rstrip(' ”」’"')
    if re.search(r"[。！？!?…；;.]$", text):
        return False
    gap = b.start_seconds - a.end_seconds
    if a.words and b.words:
        try:
            gap = max(gap, float(b.words[0]["start"]) - float(a.words[-1]["end"]))
        except (KeyError, TypeError, ValueError):
            pass
    # 短标签缺标点时不凭时间相接就把两条独立标题连成一句。
    return gap <= 0.75 and (len(text) >= 4 or text.endswith(("，", ",", "、", "：")))


def dialogue_ranges(video, query):
    key = normalize_topic(query)
    if len(key) < 2:
        return []
    cues = video.subtitles
    groups = []
    for i, cue in enumerate(cues):
        if (not groups or not _continues(cues[i-1], cue)
                or cue.end_seconds - cues[groups[-1][0]].start_seconds > 18):
            groups.append([i, i])
        else:
            groups[-1][1] = i
    hits = []
    for first, last in groups:
        text = "".join(c.text for c in cues[first:last+1])
        if key not in normalize_topic(text):
            continue
        if hits and first == hits[-1][1]+1 and cues[first].start_seconds - cues[first-1].end_seconds <= 2:
            hits[-1][1] = last
        else:
            hits.append([first, last])
    ranges = []
    for first, last in hits:
        a, b = cues[first].start_seconds, cues[last].end_seconds
        left = (cues[first-1].end_seconds+a)/2 if first else 0
        right = (b+cues[last+1].start_seconds)/2 if last+1 < len(cues) else video.duration_seconds
        ranges.append(dict(start=round(max(left, a-0.16), 3), end=round(min(right, b+0.16), 3),
                           text="".join(c.text for c in cues[first:last+1]),
                           anchor=a))
    return ranges


def confident(row, query, scenes):
    if row.get("cue"):
        return True
    desc = (row.get("description") or "").casefold()
    if "具体主体和动作需要视觉模型复核" in desc:
        desc = ""
    if len(query) >= 2 and query.casefold() in desc:
        return True
    # 不让“海边”一词替“海边火箭发射”背书。只对已覆盖的场景词启用视觉兜底。
    rest = query
    patterns = []
    for pattern in scenes:
        if re.search(pattern, rest):
            patterns.append(pattern)
            rest = re.sub(pattern, "", rest)
    if desc and row.get("score", 0) >= 0.45:
        # 已有描述可交叉核对时，要求两个不同的内容线索。避免仅凭候选内相对排名决策。
        cues = [
            "相片|照片", "作曲家|音乐家", "窗户|窗边|靠窗|窗前", "白裙|白纱|婚纱",
            "女士|女子|女人|女性|女", "男子|男士|男人|男性|男", "树影|剪影",
            "傍晚|落日|日落|夕阳", "纸|材料|文件", "图案|图标", "网页|页面|条目",
            "侧脸|侧面", "黄色|黄花|金色", "白底|白色背景", "人物|头像|人像",
            "写东西|写字|记录", "礼服|西装", "举起|抬起", "片尾|标识|标志",
        ]
        signals = {p for p in cues if re.search(p, desc)}
        # 相同线索在多个词表中出现时只计一次。
        remaining = query
        for p in patterns:
            if re.search(p, desc):
                remaining = re.sub(p, " ", remaining)
        signals = {p for p in signals if re.search(p, remaining)}
        if (all(re.search(p, desc) for p in patterns)
                and len(patterns) + len(signals) >= 2
                and row.get("lexical_score", 0) >= 0.30):
            return True
        names = re.findall("[a-z]{4,}", query.casefold())
        if names and all(word in desc for word in names) and row.get("lexical_score", 0) >= 0.45:
            return True
    if not patterns or rest.strip("的在有与里上和"):
        return False
    if all(re.search(pattern, desc) for pattern in patterns):
        return True
    if desc and len(patterns) > 1:
        return False
    return (row.get("image_score") or 0) >= 0.28 and row.get("semantic_score", 0) >= 0.55


def add_dialogue(rows, videos, query):
    by_id = {(r["video_id"], r["shot_id"]): r for r in rows}
    for video in videos:
        for match in dialogue_ranges(video, query):
            anchor = match.pop("anchor")
            shot = next((s for s in video.shots if s.start_seconds <= anchor < s.end_seconds), None)
            if not shot:
                continue
            key = (video.video_id, shot.shot_id)
            if key not in by_id:
                row = dict(video_id=video.video_id, shot_id=shot.shot_id, score=1,
                           start_seconds=shot.start_seconds, end_seconds=shot.end_seconds,
                           description=shot.description, transcript=shot.transcript,
                           strategy="subtitle_phrase", representative_frame=shot.representative_frame)
                rows.append(row)
                by_id[key] = row
            row = by_id[key]
            row.setdefault("cue", match)
            row.setdefault("ranges", []).append(match)
    rows.sort(key=lambda r: not r.get("cue"))


def fingerprint(video, shot):
    """仅为选中的无对白镜头读取已落盘的向量和缩略图。"""
    path = shot.representative_frame
    row = shot.metadata.get("clip_index_row")
    index_path = video.metadata.get("clip_image_index_path")
    if not path or row is None or not index_path:
        return None
    try:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        index = load_faiss_index(index_path)
        if frame is None or not 0 <= row < index.ntotal:
            return None
        return index.reconstruct(row), cv2.resize(frame, (32, 18)).astype(float)
    except (OSError, RuntimeError, ValueError, cv2.error):
        return None


def duplicate_visual(current, previous):
    if current is None:
        return False
    vec, frame = current
    return any(v.shape == vec.shape and float(vec @ v) >= 0.985
               and np.abs(frame - f).mean() <= 6 for v, f in previous)
