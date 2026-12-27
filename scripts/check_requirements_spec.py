"""检查需求规格说明书的验收基线标记。"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MARKERS = (
    "文档版本**　v0.2",
    "文档作者**　徐凌锋",
    "目标值",
    "实测值",
    "FR-01",
    "FR-81",
    "NFR-01",
    "NFR-11",
    "六层架构",
    "五个区域",
    "DELETE_SILENCE",
    "-ss` 放在 `-i` 之后",
)


def check_requirements(path: Path | None = None) -> list[str]:
    text = (path or ROOT / "需求规格说明书.md").read_text(encoding="utf-8")
    return [f"需求规格说明书缺少标记：{marker}" for marker in REQUIRED_MARKERS if marker not in text]


def main() -> int:
    errors = check_requirements()
    if errors:
        print("❌ 需求规格说明书静态检查失败")
        for error in errors:
            print(f"- {error}")
        return 1
    print("✅ 需求规格说明书静态检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
