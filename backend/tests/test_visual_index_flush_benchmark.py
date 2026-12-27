import numpy as np

from scripts.benchmark_visual_index_flush import benchmark_interval
from backend.app.services.index_pipeline import load_faiss_index


def test_benchmark_interval_keeps_final_rows_and_reports_write_reduction(tmp_path):
    image = np.eye(8, dtype="float32")
    text = np.flip(image, axis=0).copy()
    one = benchmark_interval(image, text, tmp_path, interval=1, block_size=2)
    three = benchmark_interval(image, text, tmp_path, interval=3, block_size=2)

    assert one["final_item_count"] == three["final_item_count"] == 8
    assert one["write_calls"] == 8
    assert three["write_calls"] == 4
    assert load_faiss_index(tmp_path / "flush_3" / "clip_image.faiss").ntotal == 8
