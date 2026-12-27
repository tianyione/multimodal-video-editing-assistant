import json
from pathlib import Path

import numpy as np
from threading import Event
from backend.app.domain.models import Shot
from backend.app.domain.models import Video
from backend.app.services import visual_blocks
from backend.app.services.visual_blocks import confirmed
from backend.app.services.artifact_contracts import sha256_file
from backend.app.services.index_pipeline import IncrementalFaissIndex, image_batches, load_faiss_index
from backend.app.services.visual_describer import VisualDescription


def test_crossing_long_shot(tmp_path):
    def scan(source, root, left, right):
        return [c for c in (5,59.96,60.04,64,245) if left < c < right]

    blocks = list(confirmed("unused",250,tmp_path,scanner=scan))
    assert [(s.start_seconds,s.end_seconds) for _,batch in blocks for s in batch] == [
        (0,5),(5,59.96),(59.96,64),(64,245),(245,250)]
    assert [end for end,_ in blocks] == [60,180,250]
    assert all(s.end_seconds<=end for end,shots in blocks for s in shots)


def test_scan_block_cleans_partial_proxy_when_ffmpeg_fails(tmp_path, monkeypatch):
    proxy = tmp_path / "scan.mp4"

    def failed_ffmpeg(args):
        proxy.write_bytes(b"partial")
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(visual_blocks, "run_ffmpeg", failed_ffmpeg)
    try:
        visual_blocks.scan_block("source.mp4", tmp_path, 0, 3)
    except RuntimeError as exc:
        assert "ffmpeg failed" in str(exc)
    else:
        raise AssertionError("FFmpeg 失败应向上传播")
    assert not proxy.exists()


def test_preprocess_is_bounded():
    counts = []

    class Fake:
        batch_size = 4
        def encode_images(self, paths):
            counts.append(len(paths))
            return np.array([[3,4] for _ in paths],dtype="float32")

    rows = image_batches(Fake(),list(range(11)))
    assert counts == [4,4,3]
    np.testing.assert_allclose(rows[:,0],.6)


def test_encode_frames_reuses_injected_provider(tmp_path, monkeypatch):
    calls = []

    class FakeProvider:
        metadata = {"provider": "fake"}

        def encode_texts(self, values):
            calls.append(self)
            return np.asarray([[1.0, 0.0] for _ in values], dtype="float32")

    provider = FakeProvider()
    monkeypatch.setattr(
        visual_blocks,
        "image_batches",
        lambda current, paths: (calls.append(current) or np.asarray([[1.0, 0.0] for _ in paths], dtype="float32")),
    )
    monkeypatch.setattr(visual_blocks, "_write_index", lambda values, target: target)
    shot = Shot("s1", 0, 1, description="测试镜头", representative_frame="frame.jpg")

    visual_blocks.encode_frames([shot], tmp_path, [], [], provider)

    assert calls[0] is provider
    assert calls[1] is provider


def test_incremental_faiss_index_appends_without_rebuilding(tmp_path):
    index = IncrementalFaissIndex()
    index.add(np.asarray([[1.0, 0.0]], dtype="float32"))
    index.add(np.asarray([[0.0, 2.0], [1.0, 1.0]], dtype="float32"))
    path = index.write(tmp_path / "clip_image.faiss")

    loaded = load_faiss_index(path)
    assert index.ntotal == 3
    assert loaded.ntotal == 3
    assert loaded.d == 2


def test_encode_frames_incremental_state_keeps_all_rows(tmp_path, monkeypatch):
    class FakeProvider:
        metadata = {"provider": "fake"}

        def encode_texts(self, values):
            return np.asarray([[1.0, 0.0] for _ in values], dtype="float32")

    provider = FakeProvider()
    monkeypatch.setattr(
        visual_blocks,
        "image_batches",
        lambda current, paths: np.asarray([[1.0, 0.0] for _ in paths], dtype="float32"),
    )
    state = {}
    first = Shot("s1", 0, 1, description="第一", representative_frame="a.jpg")
    second = Shot("s2", 1, 2, description="第二", representative_frame="b.jpg")
    visual_blocks.encode_frames([first], tmp_path / "one", [], [], provider, state)
    visual_blocks.encode_frames([second], tmp_path / "two", [], [], provider, state)

    assert load_faiss_index(tmp_path / "two" / "clip_image.faiss").ntotal == 2
    assert load_faiss_index(tmp_path / "two" / "clip_text.faiss").ntotal == 2


def test_encode_frames_can_defer_index_serialization_until_flush(tmp_path, monkeypatch):
    class FakeProvider:
        metadata = {"provider": "fake"}

        def encode_texts(self, values):
            return np.asarray([[1.0, 0.0] for _ in values], dtype="float32")

    monkeypatch.setattr(
        visual_blocks,
        "image_batches",
        lambda current, paths: np.asarray([[1.0, 0.0] for _ in paths], dtype="float32"),
    )
    state = {}
    shot = Shot("s1", 0, 1, description="第一", representative_frame="a.jpg")
    visual_blocks.encode_frames([shot], tmp_path / "deferred", [], [], FakeProvider(), state, write_index=False)
    assert not (tmp_path / "deferred" / "clip_image.faiss").exists()
    visual_blocks.encode_frames([shot], tmp_path / "flushed", [], [], FakeProvider(), state, write_index=True)
    assert load_faiss_index(tmp_path / "flushed" / "clip_image.faiss").ntotal == 2


def test_visual_stream_reuses_visual_describer_across_blocks(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"fixture-frame")
    batches = [
        [Shot("s1", 0, 1)],
        [Shot("s2", 1, 2)],
    ]
    monkeypatch.setattr(visual_blocks, "confirmed", lambda *args, **kwargs: iter([(1, batches[0]), (2, batches[1])]))
    monkeypatch.setattr(
        visual_blocks,
        "extract_representative_frames",
        lambda source_path, shots, output_dir: [setattr(shot, "representative_frame", str(frame)) for shot in shots],
    )
    monkeypatch.setattr(visual_blocks, "assign_transcripts_to_shots", lambda *args, **kwargs: None)
    builds = []

    class FakeDescriber:
        def describe(self, paths):
            return [VisualDescription(str(path), "测试", "fake", 0.5) for path in paths]

    monkeypatch.setattr(visual_blocks, "build_visual_describer", lambda: (builds.append(True) or FakeDescriber()))
    video = type("Video", (), {
        "source_path": str(source), "metadata": {}, "duration_seconds": 2,
        "subtitles": [], "video_id": "v1",
    })()
    visual_blocks.visual_stream(video, tmp_path / "run", lambda *args: None, Event())
    assert len(builds) == 1


def test_visual_stream_final_flush_publishes_complete_clip_bundle(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"fixture-frame")
    batches = [[Shot(f"s{i}", i, i + 1)] for i in range(4)]
    monkeypatch.setenv("VIDEO_ASSISTANT_ENABLE_CLIP", "1")
    monkeypatch.setenv("VIDEO_ASSISTANT_CLIP_INDEX_FLUSH_BLOCKS", "3")
    monkeypatch.setattr(
        visual_blocks,
        "confirmed",
        lambda *args, **kwargs: iter([(i + 1, batch) for i, batch in enumerate(batches)]),
    )
    monkeypatch.setattr(
        visual_blocks,
        "extract_representative_frames",
        lambda source_path, shots, output_dir: [
            setattr(shot, "representative_frame", str(frame)) for shot in shots
        ],
    )
    monkeypatch.setattr(visual_blocks, "assign_transcripts_to_shots", lambda *args, **kwargs: None)

    class FakeDescriber:
        def describe(self, paths):
            return [VisualDescription(str(path), "测试", "fake", 0.5) for path in paths]

    class FakeProvider:
        metadata = {"provider": "fake"}

        def encode_texts(self, values):
            return np.asarray([[1.0, 0.0] for _ in values], dtype="float32")

    monkeypatch.setattr(visual_blocks, "build_visual_describer", lambda: FakeDescriber())
    monkeypatch.setattr(visual_blocks, "build_clip_provider", lambda: FakeProvider())
    monkeypatch.setattr(
        visual_blocks,
        "image_batches",
        lambda provider, paths: np.asarray([[1.0, 0.0] for _ in paths], dtype="float32"),
    )
    write_calls = []
    original_write = visual_blocks.IncrementalFaissIndex.write

    def counted_write(index, target):
        write_calls.append(Path(target).name)
        return original_write(index, target)

    monkeypatch.setattr(visual_blocks.IncrementalFaissIndex, "write", counted_write)
    published = []
    video = type(
        "Video",
        (),
        {
            "source_path": str(source),
            "metadata": {},
            "duration_seconds": 4,
            "subtitles": [],
            "video_id": "v1",
        },
    )()

    result = visual_blocks.visual_stream(
        video,
        tmp_path / "run",
        lambda end, shots, paths: published.append((end, list(shots), dict(paths))),
        Event(),
    )

    assert result["clip_status"] == "success"
    assert published[-1][2]["clip_flush_interval_blocks"] == 3
    metadata_path = Path(published[-1][2]["clip_index_metadata_path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf8"))
    assert metadata["final_flush"] is True
    assert metadata["item_count"] == 4
    assert metadata["image_index_sha256"] == sha256_file(published[-1][2]["clip_image_index_path"])
    assert metadata["text_index_sha256"] == sha256_file(published[-1][2]["clip_text_index_path"])
    assert load_faiss_index(Path(published[-1][2]["clip_image_index_path"])).ntotal == 4
    assert len(write_calls) == 4  # 第 3 块刷新一次，最后一块强制刷新一次


def test_visual_stream_writes_manifest_when_no_block_is_available(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"placeholder")
    monkeypatch.setattr(visual_blocks, "confirmed", lambda *args, **kwargs: iter(()))
    video = Video("v0", str(source), 0)

    result = visual_blocks.visual_stream(
        video,
        tmp_path / "visual",
        lambda *args: None,
        Event(),
    )

    manifest = (tmp_path / "visual" / "visual_manifest.json").read_text(encoding="utf8")
    assert '"completed_until": 0.0' in manifest
    assert result["shot_count"] == 0
