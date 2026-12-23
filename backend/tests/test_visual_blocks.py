import numpy as np
from backend.app.services.visual_blocks import confirmed
from backend.app.services.index_pipeline import image_batches


def test_crossing_long_shot(tmp_path):
    def scan(source, root, left, right):
        return [c for c in (5,59.96,60.04,64,245) if left < c < right]

    blocks = list(confirmed("unused",250,tmp_path,scanner=scan))
    assert [(s.start_seconds,s.end_seconds) for _,batch in blocks for s in batch] == [
        (0,5),(5,59.96),(59.96,64),(64,245),(245,250)]
    assert [end for end,_ in blocks] == [60,180,250]
    assert all(s.end_seconds<=end for end,shots in blocks for s in shots)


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
