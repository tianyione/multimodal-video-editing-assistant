"""检查正式五区 WebUI 的静态契约，不启动服务、不读取媒体。"""

from __future__ import annotations

from pathlib import Path
import sys


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[1]


REQUIRED_MARKERS = {
    "素材上传与预览区": {
        "html": ("素材库", "@change=\"upload\"", "导入视频", "进度 {{job.progress}}%"),
        "js": ("upload(event)", "/videos", "mediaUrl()"),
    },
    "镜头浏览与时间轴入口": {
        "html": ("镜头", "class=\"thumb\"", "添加到时间轴"),
        "js": ("shots()", "frame(s)", "add(", "current_stage"),
    },
    "字幕查看与编辑区": {
        "html": ("原片字幕", "保存字幕", "查找这段视频的对白"),
        "js": ("editCue(", "saveCue(", "/subtitles"),
    },
    "自然语言检索区": {
        "html": ("搜索画面或对白", "@submit.prevent=\"search\"", "搜索"),
        "js": ("search()", "/candidates", "正在检索镜头"),
    },
    "脚本生成校验与导出区": {
        "html": ("剪辑要求", "生成剪辑方案", "校验方案", "渲染并预览"),
        "js": ("generate(", "validatePlan(", "/timeline/inspect", "submit(", "/exports"),
    },
}


def check_contract(index_path: Path | None = None, script_path: Path | None = None) -> list[str]:
    index = (index_path or ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    script = (script_path or ROOT / "frontend" / "studio.js").read_text(encoding="utf-8")
    errors: list[str] = []
    for zone, markers in REQUIRED_MARKERS.items():
        for marker in markers["html"]:
            if marker not in index:
                errors.append(f"{zone} 缺少 HTML 标记：{marker}")
        for marker in markers["js"]:
            if marker not in script:
                errors.append(f"{zone} 缺少 JS 标记：{marker}")
    return errors


def main() -> int:
    errors = check_contract()
    if errors:
        print("❌ 五区 WebUI 静态契约检查失败")
        for error in errors:
            print(f"- {error}")
        return 1
    print("✅ 五区 WebUI 静态契约检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
