"""从中文查询和镜头描述中交叉核对实体、动作与限定条件。"""

import re
from functools import lru_cache


# 查询用词与描述中可接受的证据分开，避免“婚礼”反向证明出现了头纱。
_CONCEPTS = (
    ("婚纱|头纱|白纱|白裙", "头纱|白纱|婚纱|白裙"),
    ("新娘", "新娘"), ("新郎", "新郎"),
    ("揭开|掀起|掀开|揭起", "揭开|掀起|掀开|揭起"),
    ("面试官|招聘者", "面试官|招聘者"),
    ("求职者|应聘者|应聘|面试|求职|招聘|找工作", "面试|求职|招聘|应聘"),
    ("写东西|书写|记录|写字", "记录|书写|写字|做笔记"),
    ("女|女子|女生|女士|女人|女性", "女"),
    ("男|男子|男生|男人|男士|男性", "男"),
    ("举起|抬起|举高", "抬起|举起|举高"),
    ("手持|拿着|手拿", "拿|手持|手握"),
    ("材料|纸张|文件", "纸|材料|文件"),
    ("靠窗|窗户|窗前|窗边", "窗户|窗边|靠窗|窗前"),
    ("两个人|两人|双人|2个人|2人", "两人|两个人|双人|一男一女|男.{0,6}女|女.{0,6}男"),
    ("小窗|小窗口", "小窗|小窗口|视频窗口"),
    ("音乐家|作曲家", "音乐家|作曲家"),
    ("礼服|西装", "西装|礼服"),
    ("金色", "金色|黑金"), ("黄色|黄花", "黄色|黄花"),
    ("绿衣|绿色上衣|绿色衣服|绿衫", "绿衣|绿色.{0,2}衣|绿衫"),
    ("相片|照片|相纸", "相片|照片|相纸"),
    ("人头像|头像|人像|肖像", "头像|人像|肖像|人物照片|人头"),
    ("拼成|拼接|拼贴|拼图", "拼贴|拼成|拼图|拼接"),
    ("侧面|侧脸", "侧脸|侧面"),
    ("插图|示意图|绘画|画像", "画|图|示意"),
    ("机械|齿轮", "机械|齿轮"), ("人头|头脑|脑袋", "人头|头脑|脑袋"),
    ("图案|图标", "图案|图标"), ("彩色", "彩色|多彩"),
    ("白色背景|白底", "白色背景|白底"), ("黑色背景|黑底", "黑色背景|黑背景|黑底"),
    ("搜索框|搜索栏|输入框|输入栏", "输入框|搜索框|搜索栏|输入栏"),
    ("页面|网页|条目", "网页|页面|条目"),
    ("诗歌|诗", "诗|poetry"), ("英文|英语", "英文|英语|[a-z]{3,}"),
    ("百科全书|百科|维基百科|wikipedia", "维基百科|wikipedia|百科全书"),
    ("标志|标识|logo", "标志|标识|logo"),
    ("日落|夕阳|落日|傍晚|晚霞|黄昏", "日落|落日|夕阳|晚霞|黄昏|傍晚"),
    ("树影|剪影", "树影|剪影"),
    ("海面|大海|海洋", "海面|海滩|海岸|海边|大海|海洋"),
)

# 仅忽略结构助词和镜头描述中的通用修饰。其它未知词必须能在同一条描述里找到。
_FILLER = re.compile(
    r"找出|找|一张图|一幅|一幕|画面|镜头|片段|对面|出镜|并排|很多|几个|年轻人|花纹|"
    r"介绍|段落|上面|提示|字样|场景|内部|下方|上方|片尾|琴边|输入了|往下|"
    r"[\s，。、“”‘’的有了着从里在上下中边和与被对是个一到把穿陪拿来坐映讲]|[人小老画水]"
)


@lru_cache(maxsize=8)
def _patterns(scenes):
    mapping = dict(_CONCEPTS)
    for pattern in scenes:
        mapping.setdefault(pattern, pattern)
    # 长词先行，同一段查询文本只能贡献一个概念。
    words = {}
    for variants, evidence in mapping.items():
        for word in variants.split("|"):
            words.setdefault(word, evidence)
    regex = re.compile("|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r"|[a-z0-9]+")
    return regex, words


def visual_evidence(query, desc, scenes):
    """返回匹配的不同概念数和缺少证据的词。未匹配的限定词不能被总分抵消。"""
    regex, words = _patterns(tuple(scenes))
    matched = set()
    missing = []

    def check(match):
        word = match[0]
        pattern = words.get(word, r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])")
        if re.search(pattern, desc):
            matched.add(pattern)
        else:
            missing.append(word)
        return " "

    rest = regex.sub(check, query.casefold())
    for token in _FILLER.sub(" ", rest).split():
        if token not in desc:
            missing.append(token)
        elif len(token) > 1:
            matched.add(token)
    return len(matched), missing


def scene_checks(query, scenes):
    """复合场景拆开查验，日出和日落使用反向提示检查混淆。"""
    rest = query.replace("棕榈树", "棕榈")
    terms = []
    for pattern, word in scenes.items():
        if re.search(pattern, rest):
            terms.append(word)
            rest = re.sub(pattern, "", rest)
    if not terms or rest.strip("的在有与里上和"):
        return [], []
    opposites = {"sunrise": "sunset", "sunset": "sunrise"}
    return terms, [opposites[w] for w in terms if w in opposites]


def verify_images(rows, terms, contrasts):
    """比较同一概念在所有镜头中的原始余弦值，保留绝对下限以防单候选误放。"""
    if not terms:
        return
    best = {}
    for term in terms:
        scores = sorted((r["_probes"][term] for r in rows), reverse=True)
        if not scores:
            return
        best[term] = (scores[0], scores[0]-scores[1] if len(scores) > 1 else 0)
    for row in rows:
        probes = row.pop("_probes")
        supported = True
        for term in terms:
            value = probes[term]
            peak, gap = best[term]
            strong = value >= 0.28
            distinct = value >= 0.24 and value == peak and gap >= 0.02
            if not (strong or distinct):
                supported = False
        for term in contrasts:
            other = "sunrise" if term == "sunset" else "sunset"
            # 日出与日落在静帧上高度相似，不能仅因压过其它无关镜头就放行。
            if probes[other] < 0.28 or probes[other] - probes[term] < 0.02:
                supported = False
        row["visual_check"] = {"supported": supported, "scores": probes}
