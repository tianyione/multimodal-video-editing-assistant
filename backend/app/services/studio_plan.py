"""本地中文指令降级路径。时间、镜头和语义选择共享一份可编辑的计划。"""

import re

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.domain.edit_script import EditScript
from backend.app.services.content_selection import duplicate_visual, fingerprint
from backend.app.services.edit_validation import validate_edit_script
from backend.app.services.pause_edit import collapse_time, find_pauses, select_cuts
from backend.app.services.subtitle_pipeline import timeline_subtitles
from backend.app.services.speech_ranges import coverage, missing
from backend.app.services.timecode import normalize_times


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    video_id: str
    shot_id: str | None = None
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = Field(default="", max_length=200)


class KeptPause(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    video_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    instruction: str = Field(max_length=500)
    segments: list[Segment] = Field(min_length=1, max_length=32)
    resolution: Literal["480p", "720p", "1080p"] = "720p"
    fade: float = Field(default=0, ge=0, le=3)
    mute: bool = False
    subtitles: bool = False
    remove_pauses: bool = False
    keep_pauses: list[KeptPause] = Field(default_factory=list, max_length=512)
    target: float | None = Field(default=None, gt=0)
    request_id: str | None = Field(default=None, pattern="^[a-f0-9]{12}$")


def can_trim(video):
    return video.status.value == "success" or video.metadata.get("upload_status") == "validated"


def make_script(project, plan: Plan) -> EditScript:
    videos = {v.video_id: v for v in project.videos}
    ops = []
    duration = 0
    cuts, timeline_cuts, suggestions = [], [], []
    keep = {(c.video_id, c.start, c.end) for c in plan.keep_pauses}
    for i, part in enumerate(plan.segments, 1):
        video = videos.get(part.video_id)
        if not video or not video.duration_seconds or not can_trim(video):
            raise ValueError(f"第 {i} 段素材未完成分析，请先处理视频")
        if part.shot_id and not any(s.shot_id == part.shot_id for s in video.shots):
            raise ValueError(f"第 {i} 段镜头已失效，请重新选择")
        if plan.subtitles and video.metadata.get("asr_status") == "partial" and any(
                missing(coverage(video), part.start, part.end)):
            raise ValueError("选段超出已转写范围，请等待后续字幕或取消烧录")
        length = part.end - part.start
        if length < 0.08 - 1e-6 or part.end > video.duration_seconds + 1e-6:
            raise ValueError(f"第 {i} 段请在 0 到 {video.duration_seconds:.3f} 秒内选取至少 0.08 秒")
        if plan.fade and length <= plan.fade * (1 if i in (1, len(plan.segments)) else 2):
            raise ValueError(f"第 {i} 段过短，请缩短转场或加长片段")
        times = {"start_seconds": part.start, "end_seconds": part.end}
        ops.extend([{"op": "SELECT", "video_id": part.video_id, "shot_id": part.shot_id, **times},
                    {"op": "TRIM", **times}])
        if plan.remove_pauses and video.metadata.get("has_audio"):
            gaps = find_pauses(video.source_path)
            for a, b in select_cuts(gaps, part.start, part.end, video.subtitles, plan.fade):
                preserve = (part.video_id, a, b) in keep
                suggestions.append(dict(video_id=part.video_id, segment=i, start=a, end=b, kept=preserve))
                if preserve:
                    continue
                cuts.append({"segment": i, "start": a, "end": b})
                origin = duration - (i - 1) * plan.fade - part.start
                timeline_cuts.append((origin + a, origin + b))
        duration += length
    joins = len(plan.segments) - 1
    if joins:
        ops.append({"op": "CONCAT", "transition": "crossfade" if plan.fade else "cut", "duration": plan.fade})
    elif plan.fade:
        raise ValueError("交叉淡化需要至少两个片段")
    duration = round(duration - joins * plan.fade, 4)
    if plan.remove_pauses:
        if len(cuts) + len(plan.segments) > 64:
            raise ValueError("片段与停顿剪点合计超过 64 个，请分段处理")
        ops.append({"op": "DELETE_SILENCE", "cuts": cuts})
        duration = collapse_time(duration, timeline_cuts)
    if plan.subtitles:
        ops.append({"op": "SUBTITLE", "source": "project", "style": "default"})
    ops.append({"op": "EXPORT", "format": "mp4", "resolution": plan.resolution, "mute": plan.mute})
    script = EditScript("compose", ops, version=len(project.edit_scripts) + 1,
                        target_duration_seconds=plan.target, metadata={
                            "plan": plan.model_dump(), "duration": duration, "parser": "local_rules"})
    if plan.subtitles:
        script.metadata["captions"] = timeline_subtitles(project, plan.segments, plan.fade)
        for cue in script.metadata["captions"]:
            if timeline_cuts:
                cue["start"] = collapse_time(cue["start"], timeline_cuts)
                cue["end"] = collapse_time(cue["end"], timeline_cuts)
    if plan.remove_pauses:
        script.metadata["pauses"] = {"count": len(cuts), "seconds": round(sum(b-a for a,b in timeline_cuts), 3)}
        script.metadata["pause_suggestions"] = suggestions
    result = validate_edit_script(script, source_duration=max(v.duration_seconds or 0 for v in videos.values()))
    if not result.valid:
        raise ValueError("，".join(f"{issue.path} {issue.message}" for issue in result.issues))
    for part in plan.segments:
        video = videos[part.video_id]
        if (video.subtitles and part.end >= video.duration_seconds - 0.04
                and video.subtitles[-1].end_seconds > part.start
                and video.subtitles[-1].text.endswith(("…", "，", ","))):
            script.metadata["warning"] = "已选至原片末尾，最后一句可能未说完，请回听或补充后续素材。"
            break
    if any(
            part.label and any(c.start_seconds < part.end <= c.end_seconds + .17 and
                               (part.end < c.end_seconds or not c.text.rstrip().endswith(("。","！","？","!","?",".")))
                               for c in videos[part.video_id].subtitles)
            for part in plan.segments):
        script.metadata.setdefault("warning", "自动选段的句末缺少明确标点，请回听前后原声并核对剪点。")
    if plan.request_id:
        record = project.planning_requests.get(plan.request_id)
        if not record or record.get("status") != "ready" or record["instruction"] != plan.instruction:
            raise ValueError("方案来源失效，请重新生成")
        script.metadata.update(record["origin"])
        script.metadata["edited"] = record["plan"] != plan.model_dump()
    return script


# 将常用中文场景词扩展为本地英文 CLIP 的图像提示，未覆盖的词仍用原句搜索。
SCENES = {
    "森林|树林|林间|山林": "forest", "瀑布|飞瀑|飞溅": "waterfall", "沙滩|海边|海滩|海岸": "beach",
    "海面|海洋|大海": "ocean", "日落|夕阳|晚霞|黄昏": "sunset", "日出|朝霞": "sunrise",
    "棕榈|椰树": "palm trees", "高山|山峰|山脉": "mountains", "河流|小溪": "river",
    "湖面|湖泊": "lake", "雪景|雪山": "snow", "天空|云朵": "sky", "草地|草原": "grassland",
    "城市|市区": "city", "夜景|夜晚": "night", "街道|马路": "street", "汽车|车辆": "car",
    "面试|招聘|求职|应聘|找工作": "job interview", "会议|开会": "meeting", "办公室": "office",
    "婚礼|婚纱|新娘|新郎": "wedding", "拥抱|相拥": "hugging", "乐器|钢琴": "musical instrument",
    "跳舞|舞蹈": "dancing", "美食|食物|菜肴": "food", "合影|合照": "group photo",
    "访谈|采访|对话": "people talking", "演讲|口播": "a person speaking",
    "女生|女子|女人|女士": "woman", "男生|男子|男人|男士": "man", "写字|记录": "writing",
    "笔记本|电脑": "computer", "花束|鲜花": "flowers", "猫咪|小猫": "cat", "小狗|狗狗": "dog",
}


def visual_prompt(query):
    words = [word for pattern, word in SCENES.items() if re.search(pattern, query)]
    return "a photo of " + " ".join(words) if words else None


def _numeral(match):
    value = match[0].replace("两", "二")
    digits = "零一二三四五六七八九"
    if "十" in value:
        tens, units = value.split("十")
        return str(10 * digits.index(tens or "一") + digits.index(units or "零"))
    return str(digits.index(value))


def _shorten(part, seconds, tail=False):
    if seconds <= 0 or part.end - part.start < seconds - 0.001:
        raise ValueError(f"“{part.label or '选中素材'}”可用 {part.end - part.start:.2f} 秒，请调整取用时长")
    if tail:
        part.start = round(part.end - seconds, 4)
    else:
        part.end = round(part.start + seconds, 4)


def _allocate(parts, budget, protected, fade):
    # 对白固定，短素材用尽后把剩余时长分给其他镜头。
    free = []
    for part in parts:
        if id(part) in protected:
            budget -= part.end - part.start
        else:
            free.append(part)
    if (free and budget < -0.001) or (not free and abs(budget) > 0.5):
        raise ValueError("目标时长与完整对白冲突，请调整时长或手动选择裁剪区间")
    if free and budget > sum(p.end - p.start for p in free) + 0.001:
        raise ValueError("所选素材不足目标时长，请缩短成片或增加镜头")
    for n, part in enumerate(sorted(free, key=lambda p: p.end - p.start)):
        take = min(part.end-part.start, budget / (len(free)-n))
        if take < 0.08 or take <= fade:
            raise ValueError("目标时长不足，请缩短转场或减少片段")
        _shorten(part, take)
        budget -= take


def _topic(clause):
    query = re.sub(r"^(?:请|帮我|把|先|切到|接上|接|放|用|选取|选择|找出|找到|找|剪出|剪辑|截取|取|加入|展示|一个|一段|关于|所有|全部)+", "", clause.strip())
    query = re.sub(r"^(?:(?:两位|两名|两个|这两位)?(?:老人|讲述者|嘉宾|他们))?(?:谈论|聊到|提到|说到|讲到|谈到|讨论|回忆|聊起|聊|讲)(?:的|关于)?", "", query)
    return re.sub(r"(?:的?(?:所有|全部|完整的?)?(?:镜头|画面|片段|内容|对话|对白|发言|部分|那段)|找出来|放在一起|按顺序|。|\d+(?:\.\d+)?秒)+$", "", query)


def _select_topics(text, shots, lookup, parts, append, protected, videos):
    text = re.sub("不要重复|避免重复|不重复|去重", "", text)
    repeat = bool(re.search(r"重复(?:使用|播放|选取)?|允许重复", text))
    twice = bool(re.search(r"(?:播放|重复|放)(?:两|2)遍", text))
    all_hits = bool(re.search("所有|全部|每处|每次", text))
    speech = bool(re.search("对白|发言|谈论|聊到|提到|说到|讲到|谈到|完整的?对话|的对话", text))
    text = re.sub(r"(?:播放|重复|放)(?:两|2)遍|允许重复|重复(?:使用|播放|选取)?|保留完整的?(?:对话|发言|对白|语句|句子)|保留原声", "", text)
    topics = re.split(r"(?:各取|每段|每个|各截|总长|总时长|剪成|拼成(?=[约为\d])|拼接|合成|导出|制作成|，共|，使用|，加上|按(?:照)?这个顺序)", text)[0]
    catalog = {(v.video_id, s.shot_id): (v, s) for v, s in shots}
    catalog.update({(v.video_id, None): (v, None) for v in videos})
    order = {key: i for i, key in enumerate(catalog)}
    fingerprints, origins = [], []
    for clause in re.split(r"(?:然后|接着|再|最后|以及|[、,，和+→])", topics):
        query = _topic(clause)
        if not query or re.fullmatch(r"静音|交叉淡化|叠化|淡入淡出|\d+p|取|保留|去掉原声|不要声音|关闭声音", query):
            continue
        rows = [r for r in lookup(query) if r.get("auto_select", True) and (not speech or r.get("cue"))]
        if not rows:
            raise ValueError(f"未找到“{query}”的可信匹配，请换用原片对白、场景关键词或镜头编号")
        if rows[0].get("cue"):
            rows = [r for r in rows if r.get("cue")]
        if all_hits:
            rows.sort(key=lambda r: order[r["video_id"], r["shot_id"]])
        for row in rows if all_hits else rows[:1]:
            video, shot = catalog[row["video_id"], row["shot_id"]]
            origin = video.metadata.get("source_sha256") or video.video_id
            ranges = row.get("ranges") or [row.get("cue")]
            for cue in ranges if all_hits else ranges[:1]:
                if cue:
                    a, b = cue["start"], cue["end"]
                    if not repeat:
                        # 不跨过无关语句。相同来源的重叠范围只保留一次。
                        overlap = next((p for p, src in zip(parts, origins)
                                        if src == origin and id(p) in protected
                                        and a < p.end and p.start < b), None)
                        if overlap:
                            overlap.start, overlap.end = min(a, overlap.start), max(b, overlap.end)
                            continue
                    part = Segment(video_id=video.video_id, shot_id=shot.shot_id if shot else None, label=query[:200],
                                   start=a, end=b)
                    parts.append(part)
                    protected.add(id(part))
                else:
                    if not repeat:
                        if any(src == origin and p.start < shot.end_seconds and shot.start_seconds < p.end
                               for p, src in zip(parts, origins)):
                            continue
                        signature = fingerprint(video, shot) if not shot.transcript else None
                        if duplicate_visual(signature, fingerprints):
                            continue
                        if signature is not None:
                            fingerprints.append(signature)
                    append(video, shot, query[:200])
                origins.append(origin)
                if len(parts) > 32:
                    raise ValueError("命中超过 32 段，请缩小范围后分批剪辑")
    if twice:
        for part in parts[:]:
            copy = part.model_copy()
            parts.append(copy)
            if id(part) in protected:
                protected.add(id(copy))


def parse_instruction(project, instruction, lookup, *, defer_captions=False):
    text = instruction.strip().lower()
    if not text or len(text) > 500:
        raise ValueError("请输入 1 至 500 字的剪辑要求")
    ready = project.videos
    if not ready:
        raise ValueError("请先导入视频")
    text = re.sub(r"\s+", "", text) if not re.search("[a-z]{2}", text) else text
    pause = re.compile(r"(?:自动)?(?:删除|剪掉|去掉|缩短|去除|压缩)(?:较长的?|多余的?|长时间的?|长)?(?:停顿|静音段?|无声段)")
    remove_pauses = bool(pause.search(text))
    if remove_pauses and re.search(r"不(?:要)?(?:自动)?(?:删除|剪掉|去掉|缩短|去除|压缩)", text):
        raise ValueError("请明确是否要缩短停顿，默认保留全部停顿")
    text = pause.sub("", text)
    if "保留原声" in text and re.search(r"静音|去掉原声|不要声音|关闭声音", text):
        raise ValueError("原声要求冲突，请明确保留原声还是静音")
    caption = re.compile(r"(不要|去掉|关闭|不加|不带|取消|加上|添加|加|烧录|带上|带|保留|配上|配)(?:中文)?字幕")
    choices = {word not in ("不要", "去掉", "关闭", "不加", "不带", "取消") for word in caption.findall(text)}
    if len(choices) > 1:
        raise ValueError("字幕要求冲突，请明确是否烧录字幕")
    subtitles = True in choices
    text = caption.sub("", text)
    if remove_pauses and not text.strip("，,。 "):
        text = "所有视频"
    if subtitles and not defer_captions and not any(v.subtitles for v in ready):
        raise ValueError("当前素材没有字幕，请先生成或添加字幕")
    if re.search(r"上一版|刚才|上次|如果|要是|别出现|排除|避开|不要(?:出现|人物|人脸)|比.+(?:多|少|长|短)|缩短|延长", text):
        raise ValueError("这条要求包含条件、相对时长或上下文修改，建议使用「请助手代拟」并保留当前时间轴。")
    text = re.sub(r"(?:[一二三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])(?=个(?!人)|段|秒|条|号|镜头|份|小时|分钟)", _numeral, text)
    text = normalize_times(text)
    if re.search(r"字幕|配乐|背景音乐|加速|慢放|倍速|倒放|静音段|竖屏|滤镜|水印|4k|分钟|不要.*(?:镜头|画面)|去掉静音|删除静音", text):
        raise ValueError("这条要求含有当前本地解析器暂不支持的操作。可指定镜头、时间、场景、静音、叠化及分辨率。")
    resolution = re.search(r"(\d{3,4})p", text)
    fade_request = re.search(r"交叉淡化|淡入淡出|叠化|渐变", text)
    fade_length = re.search(r"(\d+(?:\.\d+)?)秒(?:的)?(?:交叉淡化|淡入淡出|叠化|渐变|转场)", text)
    fade = float(fade_length[1]) if fade_length else (0.5 if fade_request else 0)
    if fade_length:
        text = text.replace(fade_length[0], "")
    elif "转场" in text and not fade_request and "无转场" not in text:
        raise ValueError("请指定交叉淡化，或使用默认硬切")
    number = r"(\d+(?:\.\d+)?)"
    ranges = re.findall(r"第?" + number + r"秒?\s*(?:到|至|[-~—])\s*第?" + number + "秒", text)
    per = re.search(r"(?:各|每)(?:个|段|条|镜头|视频|素材|都|取|截取|保留|前|用|长|为)*" + number + "秒", text)
    total = re.search(r"(?:总长|共|总时长|合计|拼成|剪成|全长|合成|成1段|成1个|成片)(?:为|约|1段|1个|时长)*" + number + "秒", text)
    length = re.search(number + "秒", text)
    sides = re.findall(r"(开头|结尾|最后|前|后)" + number + "秒", text)
    target = float(total[1]) if total else None
    if per:
        each = float(per[1])
    elif length and not total and not ranges:
        each = float(length[1])
    else:
        each = None
    shots = [(v, s) for v in ready for s in v.shots]
    parts = []
    protected = set()

    def append(video, shot=None, label=""):
        begin = shot.start_seconds if shot else 0
        end = min(shot.end_seconds, video.duration_seconds) if shot else video.duration_seconds
        parts.append(Segment(video_id=video.video_id, shot_id=shot.shot_id if shot else None,
                             start=begin, end=end, label=label))

    refs = re.findall(r"第(\d+)(?:个|段|条|号)?(镜头|素材|视频)", text)
    if not refs:
        refs = [(i, "镜头") for i in re.findall(r"镜头(\d+)(?![\d秒])", text)]
    if len(refs) > 32 or len(ranges) > 32:
        raise ValueError("一次最多选择 32 个片段")
    text = re.sub(r"^(?:请|帮我|把|将|从)*(?:所有|全部)的?(?:视频|素材)(?:里|中)的?", "所有", text)
    if refs and re.search(r"关于|谈到|谈论|说到|提到|聊到|对白|对话|出现|包含|讲到", text):
        raise ValueError("请单独输入对白关键词，或用素材编号和时间范围精确选取")
    if refs and ranges and len(refs)>1 and len(refs)!=len(ranges):
        raise ValueError("请为每个视频明确指定一个时间区间")
    if refs:
        for index, kind in refs:
            pool = shots if kind == "镜头" else [(v, None) for v in ready]
            if not 1 <= int(index) <= len(pool):
                raise ValueError(f"找不到第 {index} 个{kind}，当前共有 {len(pool)} 个")
            append(*pool[int(index) - 1], f"第{index}个{kind}")
    elif ranges:
        if len(ready) != 1:
            raise ValueError("多个视频时，请写明时间范围属于第几个视频")
        append(ready[0])
    elif re.match(r"^(?:请|帮我|把|将)*(?:(?:所有|全部|每)(?:个|段|条)?(?:视频|素材)|按(?:照)?上传顺序|按顺序拼接)", text) and not visual_prompt(text):
        for video in ready:
            append(video)
    elif len(ready) == 1 and re.match(r"^(?:请|帮我|把|截取|取|视频|素材|的)*(?:开头|结尾|前|后|最后)\d+(?:\.\d+)?秒", text) and not visual_prompt(text):
        append(ready[0])
    else:
        if re.search("所有|全部|最后一次|每次", text) and any(
                v.metadata.get("visual_status") == "partial" or v.metadata.get("asr_status") == "partial" for v in ready):
            raise ValueError("分析尚未完成，暂时只能在已处理范围内搜索，不能确定全部或最后一次")
        if not shots and not any(v.subtitles for v in ready):
            raise ValueError("当前仅可按时间剪辑，检索内容请先分析素材")
        _select_topics(text, shots, lookup, parts, append, protected, ready)
    if defer_captions and (not ranges or len(ranges) != 1 or not subtitles):
        raise ValueError("请指定单一字幕区间")
    if not parts:
        raise ValueError("请指定场景、镜头编号或裁剪区间")
    if ranges:
        if len(parts) == 1 and not parts[0].shot_id:
            parts = [parts[0].model_copy() for _ in ranges]
        if len(parts) != len(ranges) or any(p.shot_id for p in parts):
            raise ValueError("请为每个视频指定一个独立的时间区间")
        for part, (start, end) in zip(parts, ranges):
            part.start, part.end = float(start), float(end)
    elif len(sides) > 1:
        if len(parts) == 1:
            parts = [parts[0].model_copy() for _ in sides]
        if len(parts) != len(sides):
            raise ValueError("请为每个片段分别指定取用时长")
        for part, (position, seconds) in zip(parts, sides):
            _shorten(part, float(seconds), position in ("最后", "结尾", "后"))
        each = None
    elif target is not None and each is None:
        _allocate(parts, target + fade * (len(parts) - 1), protected, fade)
    elif len(parts) > 1 and length and not per and not sides:
        target = float(length[1])
        each = None
        _allocate(parts, target + fade * (len(parts) - 1), protected, fade)
    if each is not None and not ranges:
        for part in parts:
            if id(part) in protected and each < part.end - part.start - 0.001:
                raise ValueError("时长不足以保留完整对白，请调整时长或手动裁剪")
            _shorten(part, each, bool(sides and sides[0][0] in ("最后", "结尾", "后")))
    return Plan(instruction=instruction, segments=parts, target=target, fade=fade, subtitles=subtitles,
                remove_pauses=remove_pauses,
                resolution=resolution[0] if resolution else "720p",
                mute=bool(re.search(r"静音|去掉原声|不要声音|关闭声音", text)))
