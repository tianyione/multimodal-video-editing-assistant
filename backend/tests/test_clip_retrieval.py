from pathlib import Path
import os

import numpy as np
import pytest

from backend.app.domain.models import Project, Shot, Video
from backend.app.services.clip_embedding import ClipEmbeddingProvider, EmbeddingUnavailableError
from backend.app.services.index_pipeline import build_clip_indices, search_faiss_index, validate_clip_index_bundle, load_faiss_index
from backend.app.services import project_pipeline
from backend.app.services.project_pipeline import new_project, new_video, process_video
from backend.app.services import search_pipeline
from backend.app.services.search_pipeline import search_project


class FakeEmbeddingProvider:
    metadata = {
        "provider": "fake_test_provider",
        "model_name": "test-vectors",
        "pretrained": "fixture",
        "library": "test",
        "library_version": "1",
        "device": "cpu",
        "dimension": 2,
        "normalized": True,
    }

    def _vector(self, value: str) -> list[float]:
        value = str(value).lower()
        return [1.0, 0.0] if "red" in value else [0.0, 1.0]

    def encode_images(self, frame_paths):
        return np.asarray([self._vector(Path(path).stem) for path in frame_paths], dtype="float32")

    def encode_texts(self, texts):
        return np.asarray([self._vector(text) for text in texts], dtype="float32")


def test_clip_indices_round_trip_and_metadata(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    result = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["red scene", "blue scene"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )

    assert result["metadata"]["metric"] == "inner_product"
    assert result["metadata"]["record_ids"] == ["s1", "s2"]
    assert len(result["metadata"]["image_index_sha256"]) == 64
    assert len(result["metadata"]["text_index_sha256"]) == 64
    hits = search_faiss_index(result["image_index_path"], provider.encode_texts(["red"]), top_k=1)
    assert hits[0]["row"] == 0
    assert hits[0]["score"] > 0.99


def test_clip_index_bundle_validation_rejects_stale_metadata(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    result = build_clip_indices(
        ["red.jpg", "blue.jpg"], ["red scene", "blue scene"], tmp_path,
        provider, record_ids=["s1", "s2"],
    )
    metadata = dict(result["metadata"], item_count=1)
    image_index = load_faiss_index(result["image_index_path"])
    text_index = load_faiss_index(result["text_index_path"])
    with pytest.raises(ValueError, match="item_count"):
        validate_clip_index_bundle(metadata, image_index, text_index)


def test_clip_index_bundle_validation_rejects_replaced_index_file(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    result = build_clip_indices(
        ["red.jpg", "blue.jpg"], ["red scene", "blue scene"], tmp_path / "original",
        provider, record_ids=["s1", "s2"],
    )
    replaced = build_clip_indices(
        ["blue.jpg", "red.jpg"], ["blue scene", "red scene"], tmp_path / "replaced",
        provider, record_ids=["s1", "s2"],
    )
    image_index = load_faiss_index(replaced["image_index_path"])
    text_index = load_faiss_index(replaced["text_index_path"])
    with pytest.raises(ValueError, match="image_index_sha256"):
        validate_clip_index_bundle(
            result["metadata"], image_index, text_index,
            replaced["image_index_path"], replaced["text_index_path"],
        )


def test_clip_index_bundle_validation_rejects_duplicate_record_ids(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    result = build_clip_indices(
        ["red.jpg", "blue.jpg"], ["red scene", "blue scene"], tmp_path,
        provider, record_ids=["s1", "s2"],
    )
    metadata = dict(result["metadata"], record_ids=["s1", "s1"])
    image_index = load_faiss_index(result["image_index_path"])
    text_index = load_faiss_index(result["text_index_path"])
    with pytest.raises(ValueError, match="不能重复"):
        validate_clip_index_bundle(metadata, image_index, text_index)


def test_clip_offline_mode_refuses_implicit_download(monkeypatch):
    monkeypatch.setenv("VIDEO_ASSISTANT_CLIP_OFFLINE", "1")
    provider = ClipEmbeddingProvider()

    with pytest.raises(EmbeddingUnavailableError, match="离线模式"):
        provider._ensure_loaded()


def test_clip_checkpoint_path_is_reported_and_missing_path_fails(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "missing.pt"
    provider = ClipEmbeddingProvider(checkpoint_path=str(checkpoint))

    assert provider.metadata["checkpoint_path"] == str(checkpoint)
    with pytest.raises(EmbeddingUnavailableError, match="本地权重不存在"):
        provider._ensure_loaded()


def test_clip_fused_search_uses_video_type_weights(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["red scene", "blue scene"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="p1",
        name="测试",
        videos=[
            Video(
                video_id="v1",
                source_path="video.mp4",
                metadata={
                    "video_type": "scenery",
                    "clip_image_index_path": indices["image_index_path"],
                    "clip_text_index_path": indices["text_index_path"],
                    "clip_index_metadata_path": indices["metadata_path"],
                },
                shots=[
                    Shot("s1", 0, 2, description="红色画面"),
                    Shot("s2", 2, 4, description="蓝色画面"),
                ],
            )
        ],
    )

    result = search_project(project, "red", embedding_provider=provider)

    assert result["strategy"] == "clip_fused_lexical_rerank"
    assert result["results"][0]["shot_id"] == "s1"
    assert result["results"][0]["weights"] == {"text": 0.3, "image": 0.7}
    assert result["results"][0]["image_score"] > result["results"][1]["image_score"]


def test_clip_bundle_cache_reuses_unchanged_files(tmp_path: Path, monkeypatch):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"], ["red scene", "blue scene"], tmp_path,
        provider, record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="cache",
        name="索引缓存测试",
        videos=[Video(
            video_id="v-cache", source_path="video.mp4",
            metadata={
                "video_type": "scenery",
                "clip_image_index_path": indices["image_index_path"],
                "clip_text_index_path": indices["text_index_path"],
                "clip_index_metadata_path": indices["metadata_path"],
            },
            shots=[Shot("s1", 0, 2, description="red scene"), Shot("s2", 2, 4, description="blue scene")],
        )],
    )
    search_pipeline.clear_clip_index_cache(reset_stats=True)
    calls = []
    original_load = search_pipeline.load_faiss_index
    monkeypatch.setattr(search_pipeline, "load_faiss_index",
                        lambda path: (calls.append(str(path)) or original_load(path)))

    search_project(project, "red", embedding_provider=provider)
    search_project(project, "blue", embedding_provider=provider)

    assert len(calls) == 2
    stats = search_pipeline.clip_index_cache_stats()
    assert stats["loads"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_clip_bundle_cache_invalidates_changed_signature(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"], ["red scene", "blue scene"], tmp_path,
        provider, record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="cache-invalidation",
        name="缓存失效",
        videos=[Video(
            video_id="v-cache-invalidation", source_path="video.mp4",
            metadata={
                "video_type": "scenery",
                "clip_image_index_path": indices["image_index_path"],
                "clip_text_index_path": indices["text_index_path"],
                "clip_index_metadata_path": indices["metadata_path"],
            },
            shots=[Shot("s1", 0, 2, description="red scene"), Shot("s2", 2, 4, description="blue scene")],
        )],
    )
    search_pipeline.clear_clip_index_cache(reset_stats=True)
    search_project(project, "red", embedding_provider=provider)
    metadata_path = Path(indices["metadata_path"])
    stat = metadata_path.stat()
    metadata_path.touch()
    os.utime(metadata_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    search_project(project, "blue", embedding_provider=provider)

    stats = search_pipeline.clip_index_cache_stats()
    assert stats["loads"] == 2
    assert stats["invalidations"] == 1
    assert stats["entries"] == 1


def test_pending_flush_index_falls_back_to_lexical_search(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["red scene", "blue scene"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="pending",
        name="待刷新索引测试",
        videos=[
            Video(
                video_id="v-pending",
                source_path="video.mp4",
                metadata={
                    "video_type": "oral",
                    "clip_status": "pending_flush",
                    "clip_image_index_path": indices["image_index_path"],
                    "clip_text_index_path": indices["text_index_path"],
                    "clip_index_metadata_path": indices["metadata_path"],
                },
                shots=[
                    Shot("s1", 0, 2, description="red scene"),
                    Shot("s2", 2, 4, description="blue scene"),
                ],
            )
        ],
    )

    result = search_project(project, "red", embedding_provider=provider)

    assert result["strategy"] == "lexical_fallback"
    assert result["results"][0]["shot_id"] == "s1"


def test_clip_fused_search_reranks_explicit_description_match(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["办公室面试", "森林瀑布"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="p2",
        name="检索重排测试",
        videos=[
            Video(
                video_id="v2",
                source_path="video.mp4",
                metadata={
                    "video_type": "scenery",
                    "clip_image_index_path": indices["image_index_path"],
                    "clip_text_index_path": indices["text_index_path"],
                    "clip_index_metadata_path": indices["metadata_path"],
                },
                shots=[
                    Shot("s1", 0, 2, description="办公室面试"),
                    Shot("s2", 2, 4, description="森林瀑布"),
                ],
            )
        ],
    )

    result = search_project(project, "森林瀑布", embedding_provider=provider)

    assert result["results"][0]["shot_id"] == "s2"
    assert result["results"][0]["lexical_score"] > 0


def test_exact_phrase_match_overrides_unrelated_clip_high_score(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["海边日落", "室内访谈对话"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="p3",
        name="完整短语重排测试",
        videos=[
            Video(
                video_id="v3",
                source_path="video.mp4",
                metadata={
                    "video_type": "scenery",
                    "clip_image_index_path": indices["image_index_path"],
                    "clip_text_index_path": indices["text_index_path"],
                    "clip_index_metadata_path": indices["metadata_path"],
                },
                shots=[
                    Shot("s1", 0, 2, description="海边橙色日落"),
                    Shot("s2", 2, 4, description="室内访谈对话"),
                ],
            )
        ],
    )
    result = search_project(project, "海边日落", embedding_provider=provider)
    assert result["results"][0]["shot_id"] == "s1"
    assert result["results"][0]["lexical_score"] >= 0.98


def test_partial_lexical_evidence_does_not_penalize_clip_score(tmp_path: Path):
    provider = FakeEmbeddingProvider()
    indices = build_clip_indices(
        ["red.jpg", "blue.jpg"],
        ["red scene", "blue scene"],
        tmp_path,
        provider,
        record_ids=["s1", "s2"],
    )
    project = Project(
        project_id="p4",
        name="部分词法增益测试",
        videos=[
            Video(
                video_id="v4",
                source_path="video.mp4",
                metadata={
                    "video_type": "scenery",
                    "clip_image_index_path": indices["image_index_path"],
                    "clip_text_index_path": indices["text_index_path"],
                    "clip_index_metadata_path": indices["metadata_path"],
                },
                shots=[
                    Shot("s1", 0, 2, description="red scene"),
                    Shot("s2", 2, 4, description="blue scene"),
                ],
            )
        ],
    )

    result = search_project(project, "red blue", embedding_provider=provider)

    first = result["results"][0]
    assert first["shot_id"] == "s1"
    assert first["score"] >= first["clip_score"]


def test_project_pipeline_records_clip_artifacts_when_enabled(tmp_path: Path, monkeypatch):
    source = Path("data/baseline/raw/scenery_01.mp4")
    if not source.exists():
        pytest.skip("本地阶段 0 媒体样本未提供")
    provider = FakeEmbeddingProvider()
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "1")
    monkeypatch.setattr(project_pipeline, "build_clip_provider", lambda: provider)
    project = new_project("阶段二处理测试")
    video = new_video(str(source))
    project.videos.append(video)

    result = process_video(project, video, tmp_path)

    assert result["clip_status"] == "success"
    assert Path(video.metadata["clip_image_index_path"]).exists()
    assert Path(video.metadata["clip_text_index_path"]).exists()
    search = search_project(project, "blue", embedding_provider=provider)
    assert search["strategy"] == "clip_fused_lexical_rerank"
