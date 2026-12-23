import sys
from types import SimpleNamespace as Obj

import numpy as np

from backend.app.services.speech_repair import gaps, recover


def test_gaps_include_block_edges():
    rows = [dict(start=4,end=5), dict(start=8,end=9)]
    assert list(gaps(rows,13)) == [(0,4),(9,13)]


def test_retry_is_restricted_to_voiced_holes(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper.audio",
                        Obj(decode_audio=lambda *a, **kw: np.zeros(160000)))
    spans = []
    monkeypatch.setitem(sys.modules, "faster_whisper.vad",
                        Obj(get_speech_timestamps=lambda *a, **kw: spans))
    calls = []

    def predict(samples, **kw):
        calls.append(len(samples))
        word = Obj(word="补听", start=.2, end=1.2, probability=.9)
        good = Obj(text="补听", no_speech_prob=.1, avg_logprob=-.3, words=[word])
        bad = Obj(text="重复"*8, no_speech_prob=.1, avg_logprob=-.3, words=[word])
        return [good, bad], None

    raw = [dict(start=0,end=2),dict(start=8,end=10)]
    model = Obj(transcribe=predict)
    assert recover("file",raw,model,"zh") == raw and not calls
    spans.append(dict(start=0,end=40000))
    rows = recover("file",raw,model,"zh")
    assert calls == [96000]
    assert rows[0] == raw[0] and rows[-1] == raw[1] and len(rows) == 3
    assert rows[1]["start"] == 2.2 and rows[1]["end"] == 3.2
    assert rows[1]["text"] == "补听"
