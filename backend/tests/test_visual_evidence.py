"""视觉选段中的同义表达、动作、属性及无描述回退。"""

import pytest

from backend.app.services.content_selection import confident
from backend.app.services.studio_plan import SCENES, _topic


@pytest.mark.parametrize("query,description", [
    ("彩色图案", "墙面都是彩色图标"),
    ("搜索栏旁边的地图", "地图旁边有输入框"),
    ("掀开头纱", "男子揭开白纱"),
    ("晚霞下的大海", "落日下的海岸"),
    ("两个人相拥", "一男一女拥抱"),
    ("女作曲家", "女性音乐家在演出"),
    ("很多彩色的小图案", "手绘彩色图标"),
])
def test_compositional_evidence(query, description):
    assert confident(dict(description=description, lexical_score=.25), query, SCENES)


@pytest.mark.parametrize("query,description", [
    ("白底的商标", "黑色背景的商标"),
    ("海边日落时的火车", "海边日落，远处是帆船"),
    ("揭开婚纱", "穿着白色婚纱的新娘"),
    ("地图上的输入框", "黑色输入框"),
    ("瀑布边的婚礼", "山林瀑布"),
    ("戴眼镜的男子", "男子看书"),
    ("舞蹈比赛", "舞蹈网页"),
    ("窗边男子在游泳", "窗户旁边有男士看书"),
])
def test_strong_rank_cannot_supply_missing_detail(query, description):
    assert not confident(dict(description=description, lexical_score=.95, image_score=.5,
                              semantic_score=1, score=1), query, SCENES)


def test_scene_without_real_description():
    row = dict(description="绿色画面，具体主体和动作需要视觉模型复核。", image_score=.1, semantic_score=1)
    assert not confident(row, "森林", SCENES)
    assert not confident(row, "绿色画面", SCENES)
    assert _topic("剪出掀开头纱的片段") == "掀开头纱"


def test_image_competition():
    from backend.app.services.visual_evidence import scene_checks, verify_images

    assert scene_checks("海边火箭", SCENES) == ([], [])
    terms, contrasts = scene_checks("海边日落", SCENES)
    rows = [{"_probes": {"beach": .26, "sunset": .29, "sunrise": .20}},
            {"_probes": {"beach": .15, "sunset": .32, "sunrise": .21}}]
    verify_images(rows, terms, contrasts)
    assert rows[0]["visual_check"]["supported"]
    assert not rows[1]["visual_check"]["supported"]
    assert "_probes" not in rows[0]


@pytest.mark.parametrize("query,score,other", [("日出", .265, .24), ("日出", .29, .30), ("日落", .29, .286)])
def test_reject_ambiguous_time(query, score, other):
    from backend.app.services.visual_evidence import scene_checks, verify_images

    terms, contrasts = scene_checks(query, SCENES)
    rows = [{"_probes": {terms[0]: score, contrasts[0]: other}}]
    verify_images(rows, terms, contrasts)
    assert not rows[0]["visual_check"]["supported"]


def test_single_weak_image_is_not_evidence():
    from backend.app.services.visual_evidence import verify_images

    rows = [{"_probes": {"forest": .25}}]
    verify_images(rows, ["forest"], [])
    assert not rows[0]["visual_check"]["supported"]
