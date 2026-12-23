import pytest

from backend.app.domain.models import Project, Video, TaskStatus
from backend.app.services.studio_plan import parse_instruction, make_script


def raw():
    return Video("v", "local.mp4", duration_seconds=7200, metadata={"upload_status": "validated"})


@pytest.mark.parametrize("text,start,end", [
    ("截取01:59:40到01:59:50", 7180, 7190),
    ("截取119分钟40秒到119分钟50秒", 7180, 7190),
    ("从第1小时20分30秒开始截取30秒", 4830, 4860),
    ("截取第2分钟到第5分钟", 120, 300),
    ("截取 01:15:32.500 到 01:16:08.200", 4532.5, 4568.2),
    ("截取最后20秒，保留原声", 7180, 7200),
    ("截取01:20—02:30", 80, 150),
])
def test_time_only(text, start, end):
    p = Project("p", "demo", [raw()])
    plan = parse_instruction(p, text, None)
    make_script(p, plan)
    assert (plan.segments[0].start, plan.segments[0].end) == (start, end)
    assert p.videos[0].status == TaskStatus.PENDING


@pytest.mark.parametrize("text", ["截取-1到3秒", "截取01:60:09到01:61:00", "截取02:01到01:02",
                                  "截取00:65到02:00", "截取7199到7201秒", "截取1到3秒，加字幕"])
def test_invalid_trim(text):
    p = Project("p", "demo", [raw()])
    with pytest.raises(ValueError):
        make_script(p, parse_instruction(p, text, None))


def test_unrelated_pending_does_not_block():
    p = Project("p", "demo", [raw(), Video("x", "unfinished")])
    make_script(p, parse_instruction(p, "第一个视频截取2到4秒", None))
    with pytest.raises(ValueError):
        make_script(p, parse_instruction(p, "第二个视频截取2到4秒", None))
