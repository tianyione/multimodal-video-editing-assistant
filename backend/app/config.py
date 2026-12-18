"""配置占位。

不在此处保存密钥，也不绑定具体云端视觉服务。正式接入前应通过环境变量或本地未提交配置提供参数。
"""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    app_name: str = "音视频剪辑智能助手"
    data_root: str = os.getenv("VIDEO_ASSISTANT_DATA_ROOT", "data")
    visual_provider: str = os.getenv("VIDEO_ASSISTANT_VISUAL_PROVIDER", "local_fallback")
    allow_cloud_visual: bool = os.getenv("VIDEO_ASSISTANT_ALLOW_CLOUD_VISUAL", "0") == "1"
    speech_environment: str = os.getenv("VIDEO_ASSISTANT_SPEECH_ENVIRONMENT", "video-assistant-asr")
    clip_enabled: bool = os.getenv("VIDEO_ASSISTANT_ENABLE_CLIP", "0") == "1"
    clip_model: str = os.getenv("VIDEO_ASSISTANT_CLIP_MODEL", "ViT-B-32-quickgelu")
    clip_pretrained: str = os.getenv("VIDEO_ASSISTANT_CLIP_PRETRAINED", "openai")
    clip_device: str = os.getenv("VIDEO_ASSISTANT_CLIP_DEVICE", "cpu")


settings = Settings()
