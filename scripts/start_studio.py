"""在项目根目录以本机离线模型配置启动工作台。"""

import os
import sys
from pathlib import Path

import uvicorn


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    weights = root / "models" / "clip" / "ViT-B-32.pt"
    os.environ.setdefault("VIDEO_ASSISTANT_CLIP_CHECKPOINT", str(weights))
    os.environ.setdefault("VIDEO_ASSISTANT_ENABLE_CLIP", "1" if Path(os.environ["VIDEO_ASSISTANT_CLIP_CHECKPOINT"]).is_file() else "0")
    os.environ.setdefault("VIDEO_ASSISTANT_CLIP_OFFLINE", "1")
    os.environ.setdefault("VIDEO_ASSISTANT_CLIP_DEVICE", "cpu")
    os.environ.setdefault("VIDEO_ASSISTANT_RUN_ISOLATED_ASR", "1")
    asr = root / "models" / "faster-whisper-small"
    if all((asr / f).is_file() for f in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")):
        os.environ.setdefault("VIDEO_ASSISTANT_ASR_MODEL", str(asr))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=int(os.getenv("VIDEO_ASSISTANT_PORT", "8000")))
