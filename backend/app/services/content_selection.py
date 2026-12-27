"""工作台自动选段。对白由原片字幕定位，视觉候选额外检查绝对证据。"""

import re

import cv2
import numpy as np

from backend.app.services.index_pipeline import load_faiss_index
from backend.app.services.visual_evidence import visual_evidence
from backend.app.services.speech_ranges import coverage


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


def _units(group):
    """只有文本仍与词级转写一致时才使用原词时间，否则保留校订字幕。"""
    for c in group:
        try:
            words = [(str(w["word"]), float(w["start"]), float(w["end"])) for w in c.words]
            if (words and "".join(w[0] for w in words).strip() == c.text.strip()
                    and all(c.start_seconds <= a <= b <= c.end_seconds for _, a, b in words)):
                yield from words
                continue
        except (TypeError, KeyError, ValueError):
            pass
        yield c.text, c.start_seconds, c.end_seconds


def _boundaries(units):
    # 优先停顿与标点。连续无标点报道中，拉长的词加新句引导语只作候选，需要回听。
    for i in range(1, len(units)):
        prev, _, end = units[i-1]
        token, start, stop = units[i]
        prefix = "".join(t for t, _, _ in units[i:i+5]).strip()
        if start-end >= .28 or re.search(r"[。！？；，、：,!?:;]$", prev.strip()):
            yield i
        elif stop-start >= .38 and re.match(
                r"我们|他们|大家|这次|现在|目前|此外|另外|于是|接下来|与此同时|全国|在.{1,4}(?:中|领域|方面)", prefix):
            yield i


def _clause_end(units, last, hi):
    """无可靠停顿而且候选落在虚词上时，退到命中之后的分句边界。"""
    tail = "".join(t for t, _, _ in units[max(last, hi-4):hi]).strip()
    if not re.search(r"(?:可能|可以|需要|如果|因为|所以|但是|或者|然后|正在|还是|就是|就|也|在|的|把|和|跟|让|会|能|要|是)$", tail):
        return hi
    for i in range(hi-1, last, -1):
        prefix = "".join(t for t, _, _ in units[i:i+3]).strip()
        previous = "".join(t for t, _, _ in units[max(0,i-3):i]).strip()
        if (re.match(r"因为|不过|但是|然后|另外|接下来", prefix)
                and not previous.endswith(tuple("是只都就还不的在把让跟和也会能要"))
                and units[i-1][2] > units[last][2] + .4):
            return i
    return hi


def _windows(group, key):
    from bisect import bisect_right
    units = list(_units(group))
    offsets = []
    pieces = []
    length = 0
    for token, _, _ in units:
        offsets.append(length)
        piece = "".join(token.casefold().split())
        pieces.append(piece)
        length += len(piece)
    text = normalize_topic("".join(pieces))
    if key not in text:
        return
    if group[-1].end_seconds - group[0].start_seconds <= 18:
        yield group[0].start_seconds, group[-1].end_seconds, group[0].start_seconds
        return
    breaks = [0, *_boundaries(units), len(units)]
    for m in re.finditer(re.escape(key), text):
        first = bisect_right(offsets, m.start()) - 1
        last = bisect_right(offsets, m.end()-1) - 1
        a, b = units[first][1], units[last][2]
        # 从命中向两侧扩展，时长只约束附加上下文，不截断匹配本身。
        left = [i for i in breaks if i <= first and a-units[i][1] <= 9]
        right = [i for i in breaks if i > last and units[i-1][2]-b <= 11]
        lo = left[-1] if left else first
        hi = right[0] if right else last+1
        if not left:
            while lo > 0 and a-units[lo-1][1] <= 6:
                lo -= 1
        if not right:
            while hi < len(units) and units[hi][2]-b <= 8:
                hi += 1
            hi = _clause_end(units, last, hi)
        yield units[lo][1], units[hi-1][2], a


def dialogue_ranges(video, query):
    key = normalize_topic("".join(query.split()))
    if len(key) < 2:
        return []
    spans = coverage(video) or [(0, video.duration_seconds)]

    def inside(a, b):
        return next(((left, right) for left, right in spans if left <= a and b <= right), None)

    cues = video.subtitles
    groups = []
    for i, cue in enumerate(cues):
        if not groups or not _continues(cues[i-1], cue) or not inside(cues[i-1].start_seconds, cue.end_seconds):
            groups.append([])
        groups[-1].append(cue)
    hits = []
    for i, group in enumerate(groups):
        for a, b, anchor in _windows(group, key):
            if hits and inside(hits[-1][0], b) and (a <= hits[-1][1] or (i == hits[-1][3]+1 and a-hits[-1][1] <= 2)):
                hits[-1][1] = max(hits[-1][1], b)
                hits[-1][3] = i
            else:
                hits.append([a, b, anchor, i])
    ranges = []
    for a, b, anchor, _ in hits:
        selected = [c for c in cues if c.end_seconds > a and c.start_seconds < b]
        if not selected or b <= a:
            continue
        left = max(((c.end_seconds+a)/2 for c in cues if c.end_seconds <= a), default=0)
        right = min(((c.start_seconds+b)/2 for c in cues if c.start_seconds >= b), default=video.duration_seconds)
        start = a if a > selected[0].start_seconds else max(left, a-.16)
        end = b if b < selected[-1].end_seconds else min(right, b+.16)
        span = inside(a,b)
        if not span:
            continue
        start, end = max(start,span[0]), min(end,span[1])
        if end <= start:
            continue
        text = "".join(t for t,x,y in _units(selected) if a <= (x+y)/2 < b)
        ranges.append(dict(start=round(start,3), end=round(end,3), text=text, anchor=anchor))
    return ranges


def confident(row, query, scenes):
    if row.get("cue"):
        return True
    desc = (row.get("description") or "").casefold()
    if "具体主体和动作需要视觉模型复核" in desc:
        check = row.get("visual_check")
        if check:
            if check["supported"] and row.get("semantic_score", 0) >= 0.55:
                return True
            if _source_hint_confident(row, query, scenes):
                return True
            return False
        desc = ""
    if len(query) >= 2 and query.casefold() in desc:
        return True
    # 对原始文件名带有完整场景词的工程素材，补充一个可解释的元数据证据。
    # 仍要求 CLIP 组合语义分足够高，并且只处理全部场景词都能映射的查询。
    if row.get("visual_check") and _source_hint_confident(row, query, scenes):
        return True
    # 不让“海边”一词替“海边火箭发射”背书。只对已覆盖的场景词启用视觉兜底。
    rest = query
    patterns = []
    for pattern in scenes:
        if re.search(pattern, rest):
            patterns.append(pattern)
            rest = re.sub(pattern, "", rest)
    if desc:
        count, missing = visual_evidence(query, desc, scenes)
        if missing:
            return False
        if count >= 2 and (row.get("lexical_score", row.get("score", 0)) >= 0.12
                           or (row.get("image_score") or 0) >= 0.27):
            return True
        if count and re.search("[a-z]{4,}", query.casefold()) and row.get("lexical_score", 0) >= 0.45:
            return True
        if count and row.get("lexical_score", row.get("score", 0)) >= 0.6:
            return True
    if not patterns or rest.strip("的在有与里上和"):
        return False
    if all(re.search(pattern, desc) for pattern in patterns):
        return True
    if desc and len(patterns) > 1:
        return False
    return (row.get("image_score") or 0) >= 0.28 and row.get("semantic_score", 0) >= 0.55


def _source_hint_confident(row, query, scenes):
    hint = str(row.get("source_hint") or "").casefold()
    if not hint:
        return False
    rest = query.casefold()
    terms = []
    for pattern, word in scenes.items():
        if re.search(pattern, rest):
            terms.append(word.casefold())
            rest = re.sub(pattern, "", rest)
    if not terms or rest.strip("的在有与里上和"):
        return False
    if not all(all(token in hint for token in term.split()) for term in terms):
        return False
    score = row.get("semantic_score", 0) or 0
    clip_score = row.get("clip_score", row.get("score", 0)) or 0
    return score >= 0.65 and clip_score >= 0.20


def add_dialogue(rows, videos, query):
    by_id = {(r["video_id"], r["shot_id"]): r for r in rows}
    for video in videos:
        for match in dialogue_ranges(video, query):
            anchor = match.pop("anchor")
            shot = next((s for s in video.shots if s.start_seconds <= anchor < s.end_seconds), None)
            if not shot:
                key = (video.video_id, None)
                if key not in by_id:
                    by_id[key] = dict(video_id=video.video_id, shot_id=None, score=1,
                                      strategy="subtitle_phrase", cue=match, ranges=[])
                    rows.append(by_id[key])
                by_id[key]["ranges"].append(match)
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
        metadata_path = video.metadata.get("clip_index_metadata_path")
        text_index_path = video.metadata.get("clip_text_index_path")
        if metadata_path and text_index_path:
            # 复用检索阶段的 bundle 缓存，避免每个去重候选重新读图像索引。
            from backend.app.services.search_pipeline import _load_clip_bundle

            _, index, _ = _load_clip_bundle(metadata_path, index_path, text_index_path)
        else:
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
