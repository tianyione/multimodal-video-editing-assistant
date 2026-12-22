"""本地中文指令降级路径。时间、镜头和语义选择共享一份可编辑的计划。"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.domain.edit_script import EditScript
from backend.app.services.edit_validation import validate_edit_script
from backend.app.services.pause_edit import collapse_time, find_pauses, select_cuts
from backend.app.services.subtitle_pipeline import timeline_subtitles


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


def make_script(project, plan: Plan) -> EditScript:
    videos = {v.video_id: v for v in project.videos}
    ops = []
    duration = 0
    cuts, timeline_cuts, suggestions = [], [], []
    keep = {(c.video_id, c.start, c.end) for c in plan.keep_pauses}
    for i, part in enumerate(plan.segments, 1):
        video = videos.get(part.video_id)
        if not video or not video.duration_seconds or video.status.value != "success":
            raise ValueError(f"第 {i} 段素材未完成分析，请先处理视频")
        if part.shot_id and not any(s.shot_id == part.shot_id for s in video.shots):
            raise ValueError(f"第 {i} 段镜头已失效，请重新选择")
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


def parse_instruction(project, instruction, lookup):
    text = instruction.strip().lower()
    if not text or len(text) > 500:
        raise ValueError("请输入 1 至 500 字的剪辑要求")
    ready = [v for v in project.videos if v.status.value == "success"]
    if not ready or len(ready) != len(project.videos):
        raise ValueError("请先完成所有素材的分析")
    text = re.sub(r"\s+", "", text) if not re.search("[a-z]{2}", text) else text
    pause = re.compile(r"(?:自动)?(?:删除|剪掉|去掉|缩短|去除|压缩)(?:较长的?|多余的?|长时间的?|长)?(?:停顿|静音段?|无声段)")
    remove_pauses = bool(pause.search(text))
    if remove_pauses and re.search(r"不(?:要)?(?:自动)?(?:删除|剪掉|去掉|缩短|去除|压缩)", text):
        raise ValueError("请明确是否要缩短停顿，默认保留全部停顿")
    text = pause.sub("", text)
    caption = re.compile(r"(不要|去掉|关闭|不加|不带|取消|加上|添加|加|烧录|带上|带|保留|配上|配)(?:中文)?字幕")
    choices = {word not in ("不要", "去掉", "关闭", "不加", "不带", "取消") for word in caption.findall(text)}
    if len(choices) > 1:
        raise ValueError("字幕要求冲突，请明确是否烧录字幕")
    subtitles = True in choices
    text = caption.sub("", text)
    if remove_pauses and not text.strip("，,。 "):
        text = "所有视频"
    if subtitles and not any(v.subtitles for v in ready):
        raise ValueError("当前素材没有字幕，请先生成或添加字幕")
    if re.search(r"上一版|刚才|上次|如果|要是|别出现|排除|避开|不要(?:出现|人物|人脸)|比.+(?:多|少|长|短)|缩短|延长", text):
        raise ValueError("这条要求包含条件、相对时长或上下文修改，建议使用「请助手代拟」并保留当前时间轴。")
    text = re.sub(r"(?:[一二三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])(?=个|段|秒|条|号|镜头|份)", _numeral, text)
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
    elif re.search(r"全部|所有|按(?:照)?上传顺序|每(?:个|段|条)?(?:视频|素材)|按顺序拼接", text) and not visual_prompt(text):
        for video in ready:
            append(video)
    elif len(ready) == 1 and re.search(r"(?:开头|结尾|前|后|最后)\d+(?:\.\d+)?秒", text) and not visual_prompt(text):
        append(ready[0])
    else:
        # 保留主题顺序，去掉时长、分辨率和导出修饰语。
        topics = re.split(r"(?:各取|每段|每个|各截|总长|总时长|剪成|拼成|拼接|合成|导出|制作成|，共|，使用|，加上|按(?:照)?这个顺序)", text)[0]
        for clause in re.split(r"(?:然后|接着|再|最后|以及|[、,，和+→])", topics):
            query = re.sub(r"^(?:请|帮我|把|先|切到|接上|接|放|用|选取|选择|找出|截取|取|加入|展示|一个|一段)+|(?:的?镜头|的?画面|的?片段|找出来|放在一起|按顺序|。|\d+(?:\.\d+)?秒)+$", "", clause.strip())
            if not query or re.fullmatch(r"静音|交叉淡化|叠化|淡入淡出|\d+p|取|保留", query):
                continue
            rows = lookup(query)
            if not rows:
                raise ValueError(f"没有找到“{query}”的候选，请换关键词或使用镜头编号")
            best = rows[0]
            video, shot = next((v, s) for v, s in shots if (v.video_id, s.shot_id) == (best["video_id"], best["shot_id"]))
            if best.get("cue"):
                cue = best["cue"]
                parts.append(Segment(video_id=video.video_id, shot_id=shot.shot_id, label=query,
                                     start=cue["start"], end=cue["end"]))
            elif parts and (parts[-1].video_id, parts[-1].shot_id) == (video.video_id, shot.shot_id):
                parts[-1].label += "、" + query
            else:
                append(video, shot, query)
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
        each = (target + fade * (len(parts) - 1)) / len(parts)
    elif len(parts) > 1 and length and not per and not sides:
        target = float(length[1])
        each = (target + fade * (len(parts) - 1)) / len(parts)
    if each is not None and not ranges:
        for part in parts:
            _shorten(part, each, bool(sides and sides[0][0] in ("最后", "结尾", "后")))
    return Plan(instruction=instruction, segments=parts, target=target, fade=fade, subtitles=subtitles,
                remove_pauses=remove_pauses,
                resolution=resolution[0] if resolution else "720p",
                mute=bool(re.search(r"静音|去掉原声|不要声音|关闭声音", text)))
