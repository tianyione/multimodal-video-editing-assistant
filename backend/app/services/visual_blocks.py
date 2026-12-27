"""分块双路检测，跨块镜头等到结束才发布，按全局时间生成不可变索引版本。"""

import json
import os
from pathlib import Path

import numpy as np

from backend.app.domain.models import Shot
from backend.app.services.artifact_contracts import stable_hash, sha256_file, write_json, installed_version
from backend.app.services.clip_embedding import build_clip_provider, EmbeddingUnavailableError
from backend.app.services.index_pipeline import (
    IncrementalFaissIndex, _write_index, _normalise_for_faiss, image_batches,
)
from backend.app.services.media_tools import run_ffmpeg
from backend.app.services.project_pipeline import assign_transcripts_to_shots
from backend.app.services.shot_pipeline import (
    detect_pyscenedetect, detect_transnet, extract_representative_frames,
    merge_boundaries, refine_boundaries, save_shots,
)
from backend.app.services.visual_describer import build_visual_describer


def scan_block(source, directory, left, right):
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "boundaries.json"
    if record.exists():
        try:
            data = json.loads(record.read_text(encoding="utf8"))
            if stable_hash(data["times"]) == data["digest"]:
                return data["times"]
        except (ValueError, KeyError, TypeError):
            pass
    proxy = directory / "scan.mp4"
    # 精确定位后在固定 25 fps 上运行两路检测。代理只用于边界检测。
    try:
        run_ffmpeg(["-y","-accurate_seek","-ss",str(left),"-t",str(right-left),"-i",str(source),
                    "-an","-vf","fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2","-c:v","libx264",
                    "-threads","3","-preset","veryfast",str(proxy)])
        learned = detect_transnet(proxy)
        light = detect_pyscenedetect(proxy)
        merged = merge_boundaries(learned, light)
        refined, _ = refine_boundaries(proxy, merged, round((right-left)*25), 25)
        times = [round(left+frame/25, 4) for frame in refined if frame]
        write_json(record, dict(times=times, digest=stable_hash(times)))
        return times
    finally:
        proxy.unlink(missing_ok=True)


def confirmed(source, duration, root, size=120, scanner=scan_block):
    start = last = 0
    count = 0
    while start < duration:
        end = min(duration, start + (60 if start == 0 else size))
        if duration-end < 5:
            end = duration
        left, right = max(0,start-3), min(duration,end+3)
        edges = scanner(source, root/f"block-{left}-{right}", left, right)
        cuts = [e for e in edges if start <= e < end]
        if end == duration:
            cuts.append(end)
        shots = []
        for cut in cuts:
            if cut <= last or (cut != duration and cut-last <= .2):
                continue
            count += 1
            shots.append(Shot(f"shot_{count:04d}", last, cut,
                              transition_type="start" if count == 1 else "detected_boundary"))
            last = cut
        yield end, shots
        start = end


def encode_frames(shots, folder, image_parts, text_parts, provider=None, index_state=None, write_index=True):
    """Encode one visual block with a reusable provider.

    Long-video processing passes the same provider for every block so the
    lazy-loaded CLIP model is not constructed repeatedly. The optional
    default keeps direct callers backwards compatible.
    """
    provider = provider or build_clip_provider()
    items = [s for s in shots if s.representative_frame]
    if len(items) != len(shots):
        raise ValueError("代表帧不全，无法发布视觉索引")
    images = image_batches(provider, [s.representative_frame for s in items])
    texts = _normalise_for_faiss(provider.encode_texts([
        (s.description or "")+" "+(s.transcript or "") for s in items]))
    if images.shape != texts.shape:
        raise ValueError("图像和文字向量尺寸不一致")
    folder.mkdir(parents=True,exist_ok=True)
    if index_state is None:
        image_parts.append(images)
        text_parts.append(texts)
        if write_index:
            for name, arrays in (("image",image_parts),("text",text_parts)):
                _write_index(np.vstack(arrays),folder/f"clip_{name}.faiss")
    else:
        image_index = index_state.setdefault("image", IncrementalFaissIndex())
        text_index = index_state.setdefault("text", IncrementalFaissIndex())
        image_index.add(images)
        text_index.add(texts)
        if write_index:
            image_index.write(folder / "clip_image.faiss")
            text_index.write(folder / "clip_text.faiss")
        index_state["dimension"] = image_index.dimension
    return provider.metadata


def visual_stream(video, directory, publish, stop):
    source = Path(video.metadata.get("source_path") or video.source_path)
    root = directory.parent / "detection" / stable_hash([
        sha256_file(source), sha256_file(__file__), sha256_file(Path(__file__).with_name("shot_pipeline.py")),
        installed_version("transnetv2-pytorch"), installed_version("scenedetect")])
    all_shots, image_parts, text_parts = [], [], []
    index_state = {}
    clip = os.getenv("VIDEO_ASSISTANT_ENABLE_CLIP")=="1"
    clip_provider = build_clip_provider() if clip else None
    visual_describer = None
    try:
        clip_flush_interval = max(1, int(os.getenv("VIDEO_ASSISTANT_CLIP_INDEX_FLUSH_BLOCKS", "3")))
    except ValueError:
        clip_flush_interval = 3
    clip_block_count = 0
    last_clip_folder = None
    last_clip_provider = None
    paths = {}
    completed_until = 0.0
    for end, batch in confirmed(source, video.duration_seconds, root):
        completed_until = end
        if batch:
            folder = directory / str(len(all_shots)+len(batch))
            extract_representative_frames(source, batch, directory / "frames")
            frames = [s for s in batch if s.representative_frame]
            if visual_describer is None:
                visual_describer = build_visual_describer()
            descriptions = visual_describer.describe([s.representative_frame for s in frames])
            for shot, desc in zip(frames, descriptions):
                shot.description = desc.text
                shot.metadata.update(visual_provider=desc.provider, visual_confidence=desc.confidence)
            assign_transcripts_to_shots(batch, [dict(start=c.start_seconds,end=c.end_seconds,text=c.text)
                                               for c in video.subtitles
                                               if c.end_seconds>batch[0].start_seconds and c.start_seconds<end])
            all_shots.extend(batch)
            if clip:
                try:
                    clip_block_count += 1
                    should_flush = clip_block_count % clip_flush_interval == 0
                    provider = encode_frames(batch, folder, image_parts, text_parts, clip_provider, index_state,
                                             write_index=should_flush)
                    last_clip_folder = folder
                    last_clip_provider = provider
                    for i, shot in enumerate(batch, len(all_shots)-len(batch)):
                        shot.metadata["clip_index_row"] = i
                    if should_flush:
                        info = write_json(folder/"clip_index_metadata.json",
                                          dict(provider=provider, record_ids=[s.shot_id for s in all_shots],
                                               item_count=len(all_shots), dimension=index_state.get("dimension"),
                                               normalized=True, metric="inner_product",
                                               flush_interval_blocks=clip_flush_interval,
                                               image_index_sha256=sha256_file(folder / "clip_image.faiss"),
                                               text_index_sha256=sha256_file(folder / "clip_text.faiss")))
                        paths = dict(clip_image_index_path=str(folder/"clip_image.faiss"),
                                     clip_text_index_path=str(folder/"clip_text.faiss"),
                                     clip_index_metadata_path=str(info), clip_status="success",clip_error=None,
                                     clip_flush_interval_blocks=clip_flush_interval)
                    else:
                        # 旧刷新点可能仍然存在，但它不包含本批镜头。标记为待刷新，
                        # 让检索层暂时走词法降级，避免把旧索引误当成完整结果。
                        paths.update(clip_status="pending_flush", clip_error=None,
                                     clip_flush_interval_blocks=clip_flush_interval)
                except (EmbeddingUnavailableError, RuntimeError, ValueError, OSError) as exc:
                    clip = False
                    paths.update(clip_status="unavailable", clip_error=str(exc))
        publish(end, all_shots, paths)
        if stop.is_set():
            break
    if clip and index_state and last_clip_folder and last_clip_provider:
        try:
            index_state["image"].write(last_clip_folder / "clip_image.faiss")
            index_state["text"].write(last_clip_folder / "clip_text.faiss")
            info = write_json(last_clip_folder / "clip_index_metadata.json",
                              dict(provider=last_clip_provider, record_ids=[s.shot_id for s in all_shots],
                                   item_count=len(all_shots), dimension=index_state.get("dimension"),
                                   normalized=True, metric="inner_product",
                                   flush_interval_blocks=clip_flush_interval, final_flush=True,
                                   image_index_sha256=sha256_file(last_clip_folder / "clip_image.faiss"),
                                   text_index_sha256=sha256_file(last_clip_folder / "clip_text.faiss")))
            paths = dict(clip_image_index_path=str(last_clip_folder / "clip_image.faiss"),
                         clip_text_index_path=str(last_clip_folder / "clip_text.faiss"),
                         clip_index_metadata_path=str(info), clip_status="success", clip_error=None,
                         clip_flush_interval_blocks=clip_flush_interval)
            # 延迟写入的最后一批在循环内已经发布过镜头，但此时才得到完整索引路径。
            # 再发布一次，确保项目状态和 visual_manifest 使用同一份最终索引元数据。
            publish(completed_until, all_shots, paths)
        except (OSError, ValueError, RuntimeError) as exc:
            paths.update(clip_status="unavailable", clip_error=str(exc))
            publish(completed_until, all_shots, paths)
    if all_shots:
        save_shots(all_shots, directory/"shots.json")
    write_json(directory/"visual_manifest.json", dict(source=str(source), duration=video.duration_seconds,
               completed_until=completed_until, shot_count=len(all_shots), paused=stop.is_set(), indices=paths))
    return dict(shot_count=len(all_shots), clip_status=paths.get("clip_status","disabled"),
                paused=stop.is_set(), video_id=video.video_id)
