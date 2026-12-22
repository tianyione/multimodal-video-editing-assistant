"""镜头切分、双路结果合并和代表帧提取。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.domain.models import Shot
from backend.app.services.media_tools import find_executable, ffmpeg_environment, run_ffmpeg


def normalize_video(source: str | Path, target: str | Path) -> Path:
    """统一视频编码和音频采样率，保留无音频输入的可处理性。"""

    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-ar",
            "16000",
            str(target_path),
        ]
    )
    return target_path


def detect_transnet(video_path: str | Path) -> list[dict[str, Any]]:
    from transnetv2_pytorch import TransNetV2

    ffmpeg = find_executable("ffmpeg")
    previous_path = os.environ.get("PATH", "")
    os.environ["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + previous_path
    try:
        model = TransNetV2(device="cpu")
        return model.detect_scenes(str(video_path))
    finally:
        os.environ["PATH"] = previous_path


def detect_pyscenedetect(video_path: str | Path) -> list[dict[str, Any]]:
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    manager = SceneManager()
    manager.add_detector(ContentDetector())
    manager.detect_scenes(video=video)
    scenes = manager.get_scene_list()
    return [
        {
            "start_frame": int(start.frame_num),
            "end_frame": int(end.frame_num) - 1,
            "start_time": start.seconds,
            "end_time": end.seconds,
        }
        for start, end in scenes
    ]


def merge_boundaries(transnet: list[dict[str, Any]], pyscene: list[dict[str, Any]], tolerance_frames: int = 5) -> list[int]:
    candidates = sorted({0, *[int(item["start_frame"]) for item in transnet], *[int(item["start_frame"]) for item in pyscene]})
    merged: list[int] = []
    for candidate in candidates:
        if not merged or candidate - merged[-1] > tolerance_frames:
            merged.append(candidate)
        elif merged[-1] != 0:
            merged[-1] = round((merged[-1] + candidate) / 2)
    return merged


def refine_boundaries(video_path, boundaries, total_frames, fps):
    """只消除有淡入或瞬时闪光证据的短镜头，保留不确定的真实快切。"""
    edges = sorted({0, *(b for b in boundaries if 0 < b < total_frames)})
    removed, decisions = set(), []
    capture = None
    try:
        for a, b in zip(edges, edges[1:] + [total_frames]):
            if (b - a) / fps >= 0.4:
                continue
            if capture is None:
                capture = cv2.VideoCapture(str(video_path))
            left, right = max(0, a - 1), min(total_frames, b + 2)
            capture.set(cv2.CAP_PROP_POS_FRAMES, left)
            frames = []
            for _ in range(left, right):
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 27)).astype(float))
            levels = np.array([f.mean() for f in frames])
            reason = "review_short"
            if len(frames) == right - left and b < total_frames:
                if (a == 0 and levels[0] < 16 and levels[-1] > 48
                        and (np.diff(levels) > 2).sum() >= 3 and np.diff(levels).min() >= -3):
                    removed.add(b)
                    reason = "fade_in"
                elif (a > 0 and np.abs(frames[0] - frames[b-left]).mean() < 12
                      and all(x < 12 or x > 243 for x in levels[1:b-left])
                      and abs(levels[0] - levels[1]) > 40):
                    removed.update((a, b))
                    reason = "flash"
            decisions.append(dict(start=a, end_exclusive=b, reason=reason,
                                  brightness=levels.round(1).tolist()))
    finally:
        if capture is not None:
            capture.release()
    return [e for e in edges if e not in removed], decisions


def build_shots(boundaries: list[int], total_frames: int, fps: float) -> list[Shot]:
    if not boundaries:
        boundaries = [0]
    shots: list[Shot] = []
    for index, start in enumerate(boundaries):
        end = boundaries[index + 1] - 1 if index + 1 < len(boundaries) else total_frames - 1
        if end < start:
            continue
        shots.append(
            Shot(
                shot_id=f"shot_{index + 1:04d}",
                start_seconds=round(start / fps, 3),
                end_seconds=round((end + 1) / fps, 3),
                transition_type="detected_boundary" if index else "start",
            )
        )
    return shots


def _laplacian_score(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_representative_frames(video_path: str | Path, shots: list[Shot], output_dir: str | Path) -> list[Shot]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    for shot in shots:
        start_frame = max(0, int(round(shot.start_seconds * fps)))
        end_frame = max(start_frame, int(round(shot.end_seconds * fps)) - 1)
        candidates = np.linspace(start_frame, end_frame, num=3, dtype=int)
        best_score = -1.0
        best_frame = None
        best_index = start_frame
        for frame_index in candidates:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                continue
            score = _laplacian_score(frame)
            if score > best_score:
                best_score, best_frame, best_index = score, frame, int(frame_index)
        if best_frame is not None:
            path = output / f"{shot.shot_id}.jpg"
            ok, encoded = cv2.imencode(".jpg", best_frame)
            if not ok:
                continue
            encoded.tofile(str(path))
            shot.representative_frame = str(path)
            shot.metadata["frame_index"] = best_index
            shot.metadata["sharpness_laplacian_variance"] = round(best_score, 3)
    capture.release()
    return shots


def save_shots(shots: list[Shot], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([shot.__dict__ for shot in shots], ensure_ascii=False, indent=2), encoding="utf-8")
    return target

