"""阶段 0 的轻量骨架检查，不执行模型或媒体处理。"""

from pathlib import Path
import sys


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    ROOT / "backend" / "app" / "main.py",
    ROOT / "backend" / "app" / "domain" / "models.py",
    ROOT / "backend" / "app" / "services" / "edit_validation.py",
    ROOT / "configs" / "default.yaml",
    ROOT / "frontend" / "README.md",
    ROOT / "scripts" / "check_environment.py",
]


def main() -> int:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED if not path.exists()]
    if missing:
        print("缺少骨架文件")
        for item in missing:
            print(item)
        return 1
    print("代码骨架检查通过，当前未启用媒体处理和云端视觉调用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

