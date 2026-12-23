"""把明确的媒体时间转换为秒数，避免把无效时间码当成检索词。"""

import re
from decimal import Decimal

_CLOCK = re.compile(r"(?<![\d.:])(?:(\d+):)?(\d+):(\d{2}(?:\.\d+)?)(?![\d.:])")
_UNITS = re.compile(r"(?:(\d+)小时)?(?:(\d+)分(?:钟)?)?(?:(\d+(?:\.\d+)?)秒)?")


def _seconds(h, m, s):
    if (h and int(m or 0) >= 60) or Decimal(s or 0) >= 60:
        raise ValueError("时间码中的秒和小时后的分钟必须小于 60")
    return f"{int(h or 0)*3600 + int(m or 0)*60 + Decimal(s or 0):f}秒"


def normalize_times(text):
    text = text.replace("：", ":")
    if re.search(r"(?:^|从|取|第|到|至|，|,)[-−]\d", text):
        raise ValueError("时间不能为负数")
    text = _CLOCK.sub(lambda m: _seconds(*m.groups()), text)
    if re.search(r"\d:|:\d", text):
        raise ValueError("时间请使用 分:秒 或 时:分:秒")
    text = re.sub(r"\d+小时(?:\d+分(?:钟)?)?(?:\d+(?:\.\d+)?秒)?|\d+分(?:钟)?(?:\d+(?:\.\d+)?秒)?",
                  lambda m: _seconds(*_UNITS.fullmatch(m[0]).groups()), text)
    number = r"(\d+(?:\.\d+)?)"
    text = re.sub(r"从?第?" + number + r"秒开始[，,]?(?:截取|取|保留)" + number + "秒",
                  lambda m: f"{m[1]}秒到{Decimal(m[1])+Decimal(m[2]):f}秒", text)
    if re.search(r"\d秒(?:到|至|[-~—])(?:第)?[-−]", text):
        raise ValueError("时间不能为负数")
    return text
